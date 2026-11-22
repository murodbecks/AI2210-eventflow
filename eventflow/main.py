"""Training entry point: one place that composes the whole pipeline.

``main.py`` ties together every stage — data loading, optional preprocessing
(:mod:`eventflow.processing`), models (:mod:`eventflow.modeling`), and
evaluation (:mod:`eventflow.evaluate`) — so notebooks, scripts, and cluster
runs all share one protocol:

    load -> group split by sequence_id -> optional DataProcessor ->
    model.fit -> Log Loss report next to the spec baselines

Use it programmatically (:func:`run`) or from the CLI::

    uv run python -m eventflow.main --model catboost
    uv run python -m eventflow.main --model marginal --subsample 500
    uv run python -m eventflow.main --model catboost \
        --params '{"n_lags": 8}' --name catboost_lag8

The default mode writes ``results/<name>.json`` (the experiment log grows one
reviewed file at a time). ``--test`` switches to the final protocol: prepare
the training and testing frames, fit on all training sequences, predict the
test prefixes (``results/predictions/<name>.csv``) and — only with the
explicit ``--score-test`` — read the test labels and print the final Log
Loss.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd

from eventflow.evaluate import (
    TEST_MIN_POSITION,
    predict_next_proba,
    score_test,
    split_sequences,
    validation_report,
)
from eventflow.modeling import (
    CatBoostNextEvent,
    MarginalModel,
    NextEventModel,
    PreviousEventModel,
    make_model,
    next_event_type,
)
from eventflow.processing import DataProcessor
from eventflow.utils import (
    SEED,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    WANDB_ENTITY,
    WANDB_PROJECT,
    load_env,
    set_seed,
)

RESULTS_DIR = Path("results")
PREDICTIONS_DIR = Path("results/predictions")


# --- data loading ---
def load_histories(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw event histories CSV (defaults to the training data)."""
    return pd.read_csv(path if path is not None else TRAIN_DATA_PATH)


# --- validation experiment ---
def run(
    model: NextEventModel | None = None,
    df: pd.DataFrame | None = None,
    *,
    processor: DataProcessor | None = None,
    n_val_sequences: int = 500,
    early_stop_fraction: float = 0.05,
    test_min_position: int = TEST_MIN_POSITION,
    seed: int = SEED,
) -> dict:
    """One standard experiment: split -> (preprocess) -> fit -> report.

    Splits whole sequences (no leakage), carves an early-stopping subset out
    of the training side, optionally fits ``processor`` on training rows only
    and applies it to every split (the processor must keep the framing
    columns — ``sequence_id``, ``event_index``, ``timestamp``, ``event_type``;
    configure :class:`~eventflow.processing.DataProcessor` with passthrough
    options, e.g. ``categorical_encoder="none"``, to achieve that), fits
    ``model`` (default: CatBoost), and reports its Log Loss next to the
    marginal and previous-event baselines on identical rows.

    Returns ``{"model", "metrics", "baselines", "classes"}``.
    """
    if df is None:
        df = load_histories()
    set_seed(seed)

    train_ids, val_ids = split_sequences(df["sequence_id"], n_val_sequences, seed)
    n_early_stop = max(1, int(early_stop_fraction * len(train_ids)))
    fit_ids, early_stop_ids = split_sequences(
        pd.Series(train_ids), n_early_stop, seed + 1
    )

    splits = {
        "train": df[df["sequence_id"].isin(fit_ids)],
        "early_stop": df[df["sequence_id"].isin(early_stop_ids)],
        "val": df[df["sequence_id"].isin(val_ids)],
    }
    if processor is not None:
        # Fitted on training rows only — never on validation.
        processor.fit(splits["train"])
        splits = {name: processor.transform(frame) for name, frame in splits.items()}
        for frame in splits.values():  # framing columns must survive
            missing = {
                "sequence_id",
                "event_index",
                "timestamp",
                "event_type",
            } - set(frame.columns)
            if missing:
                raise ValueError(
                    f"processor dropped framing columns: {sorted(missing)}"
                )

    classes = sorted(df["event_type"].unique().tolist())
    model = model if model is not None else CatBoostNextEvent()
    model.fit(splits["train"], eval_histories=splits["early_stop"])

    y_val = next_event_type(splits["val"])
    proba = model.predict_proba(splits["val"])
    positions = splits["val"]["event_index"].reset_index(drop=True).to_numpy()
    seq_val = splits["val"]["sequence_id"].to_numpy()
    proba, y_val = proba.reset_index(drop=True), y_val.reset_index(drop=True)
    report_kwargs = {
        "sequence_ids": seq_val,
        "positions": positions,
        "test_min_position": test_min_position,
    }

    metrics = validation_report(y_val, proba, classes, **report_kwargs)
    baselines = {}
    for name, baseline in (
        ("marginal", MarginalModel()),
        ("previous_event", PreviousEventModel()),
    ):
        baseline.fit(splits["train"])
        baselines[name] = validation_report(
            y_val,
            baseline.predict_proba(splits["val"]).reset_index(drop=True),
            classes,
            **report_kwargs,
        )

    return {
        "model": model,
        "metrics": metrics,
        "baselines": baselines,
        "classes": classes,
    }


# --- final test protocol ---
def run_test(
    model: NextEventModel,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    early_stop_fraction: float = 0.05,
    seed: int = SEED,
) -> pd.DataFrame:
    """Final protocol: fit on ALL training sequences, predict the test prefixes.

    Early stopping still uses a small training-side subset (never the test
    data). Returns the submission-format probabilities from
    :func:`eventflow.evaluate.predict_next_proba`.
    """
    set_seed(seed)
    n_early_stop = max(1, int(early_stop_fraction * train["sequence_id"].nunique()))
    fit_ids, early_stop_ids = split_sequences(
        train["sequence_id"], n_early_stop, seed + 1
    )
    model.fit(
        train[train["sequence_id"].isin(fit_ids)],
        eval_histories=train[train["sequence_id"].isin(early_stop_ids)],
    )
    return predict_next_proba(model, test)


# --- results ---
def _summary(name: str, result: dict, minutes: float) -> dict:
    """JSON-serialisable view of one run (the experiment log record)."""

    def view(metrics: dict) -> dict:
        return {k: round(v, 4) for k, v in metrics.items() if k != "per_class_cost"}

    return {
        "name": name,
        "minutes": round(minutes, 1),
        "metrics": view(result["metrics"]),
        "baselines": {k: view(v) for k, v in result["baselines"].items()},
        "per_class_cost": {
            k: round(v, 3) for k, v in result["metrics"]["per_class_cost"].items()
        },
    }


# --- tracking ---
def tracker_start(name: str, config: dict):
    """Start a wandb run; degrade to no-op (warn once) when unavailable."""
    load_env()
    try:
        import wandb

        return wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=name,
            config=config,
            reinit="finish_previous",
        )
    except Exception as exc:  # tracking must never block training
        print(f"wandb unavailable ({exc}); continuing untracked.")
        return None


def log_history(tracker, model: NextEventModel) -> None:
    """Replay step curves: train/loss and train/holdout_loss.

    Two history layouts are supported: per-index series (boosted trees, one
    value per iteration) and per-batch trains with epoch-boundary holdout
    marks (``holdout_steps``, neural models). All events are replayed in one
    monotonically increasing pass — wandb silently drops out-of-order steps.
    Skipped entirely when live logging already streamed the same values.
    """
    history = getattr(model, "history_", None)
    if not tracker or not history:
        return
    train = history.get("train", [])
    holdout = history.get("holdout", [])
    steps = history.get("holdout_steps")
    events = [(step, "train/loss", loss) for step, loss in enumerate(train)]
    if steps is None:
        events += [
            (step, "train/holdout_loss", loss) for step, loss in enumerate(holdout)
        ]
    else:
        events += [
            (step, "train/holdout_loss", loss) for step, loss in zip(steps, holdout)
        ]
    events.sort(key=lambda event: event[0])
    for step, group in itertools.groupby(events, key=lambda event: event[0]):
        tracker.log({key: value for _, key, value in group}, step=step)


def log_validation(tracker, result: dict) -> None:
    """End-of-run validation report. Baselines stay in the local json only."""
    if not tracker:
        return
    metrics = result["metrics"]
    tracker.log(
        {
            "val/log_loss": metrics["log_loss"],
            "val/log_loss_last": metrics.get("log_loss_last"),
            "val/accuracy": metrics["accuracy"],
            "val/f1_macro": metrics["f1_macro"],
        }
    )
    tracker.log(
        {
            f"features/class_cost_{cls}": cost
            for cls, cost in metrics["per_class_cost"].items()
        }
    )


def log_features(tracker, model: NextEventModel) -> None:
    """features/importance bar chart for models that expose importances."""
    if not tracker or not hasattr(model, "feature_importance"):
        return
    import wandb

    importance = model.feature_importance().head(20)
    table = wandb.Table(
        columns=["feature", "importance"],
        data=[
            (feature, round(float(value), 3)) for feature, value in importance.items()
        ],
    )
    tracker.log(
        {
            "features/importance": wandb.plot.bar(
                table, "feature", "importance", title="feature importance"
            )
        }
    )


def log_processor(tracker, model: NextEventModel) -> None:
    """Record the model's fitted DataProcessor settings in the run config.

    Informational only (wandb config panel, no charts): which imputer /
    scaler / encoder a deep model used, straight from the fitted processor.
    """
    processor = getattr(model, "processor_", None)
    if tracker and processor is not None:
        tracker.config.update({"processor": processor.get_params()})


# --- cli ---
def main(argv: list[str] | None = None) -> None:
    """CLI: train one model (validation mode) or run the final test protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="catboost", help="see make_model()")
    parser.add_argument(
        "--name",
        default=None,
        help="run name (wandb + results/<name>.json); defaults to the model "
        "name. Name runs by what varies: catboost-lag10, catboost-time, "
        "gru-d128. Refused if the results file already exists.",
    )
    parser.add_argument("--params", default="{}", help="JSON dict of model kwargs")
    parser.add_argument("--n-val-sequences", type=int, default=500)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="skip wandb logging for this run",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="final protocol: fit on all training sequences and predict the "
        "test prefixes -> results/predictions/<name>.csv",
    )
    parser.add_argument(
        "--score-test",
        action="store_true",
        help="with --test: read the test labels and print the final Log Loss. "
        "FINAL EVALUATION — never use for model comparison or tuning.",
    )
    args = parser.parse_args(argv)

    model = make_model(args.model, **json.loads(args.params))
    name = args.name or args.model
    if not args.test and (RESULTS_DIR / f"{name}.json").exists():
        raise SystemExit(
            f"results/{name}.json already exists — pick a new --name "
            "(runs are the experiment log; don't overwrite them)."
        )

    if args.test:
        if args.subsample is not None:
            raise SystemExit("--subsample makes no sense with --test")
        test_name = f"{name}-test"
        config = {
            "protocol": "test",
            "model": args.model,
            "params": getattr(model, "params", {}),
            "seed": args.seed,
        }
        tracker = None if args.no_track else tracker_start(test_name, config)
        if tracker:
            model.logger = lambda payload, step: tracker.log(payload, step=step)

        train, test = load_histories(), pd.read_csv(TEST_DATA_PATH)
        print(
            f"final protocol [{name}]: fitting on {train['sequence_id'].nunique()} "
            f"sequences, predicting {test['sequence_id'].nunique()} test prefixes ...",
            flush=True,
        )
        t0 = time.time()
        proba = run_test(model, train, test, seed=args.seed)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = PREDICTIONS_DIR / f"{test_name}.csv"
        proba.to_csv(out, index_label="sequence_id")
        print(f"predictions for {len(proba)} test sequences -> {out}")

        log_processor(tracker, model)
        if args.score_test:
            loss = score_test(proba)
            if tracker:
                tracker.log({"test/log_loss": loss})
                tracker.finish()
            print("=" * 60)
            print(f"FINAL test Log Loss [{test_name}]: {loss:.4f}")
            print("(final evaluation only — do not tune against this number)")
            print("=" * 60)
        elif tracker:
            tracker.finish()
        return

    df = load_histories()
    if args.subsample is not None:
        keep = df["sequence_id"].unique()[: args.subsample]
        df = df[df["sequence_id"].isin(keep)].reset_index(drop=True)
        print(f"subsampled to {len(keep)} sequences", flush=True)

    config = {
        "protocol": "val",
        "model": args.model,
        "params": getattr(model, "params", {}),
        "context_only": getattr(model, "context_only", False),
        "seed": args.seed,
        "n_val_sequences": args.n_val_sequences,
        "subsample": args.subsample,
        "n_sequences": int(df["sequence_id"].nunique()),
        "n_rows": len(df),
    }
    tracker = None if args.no_track else tracker_start(name, config)
    if tracker:
        model.logger = lambda payload, step: tracker.log(payload, step=step)

    print(f"training {name} on {df['sequence_id'].nunique()} sequences ...", flush=True)
    t0 = time.time()
    result = run(model, df=df, n_val_sequences=args.n_val_sequences, seed=args.seed)
    model.logger = None  # detach the sink; the fitted model stays tracker-free
    summary = _summary(name, result, (time.time() - t0) / 60)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["metrics"], indent=2))
    print(json.dumps(summary["baselines"]["previous_event"], indent=2))
    print(f"\nwritten to {out}")

    if not getattr(model, "history_live_", False):
        # replay curves for models that do not stream them live (CatBoost)
        log_history(tracker, model)
    log_validation(tracker, result)
    log_features(tracker, model)
    log_processor(tracker, model)
    if tracker:
        tracker.finish()


if __name__ == "__main__":
    main()
