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
import json
import time
from pathlib import Path

import pandas as pd

from eventflow.evaluate import (
    log_loss_report,
    predict_next_proba,
    score_test,
    split_sequences,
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
    report_kwargs = {"sequence_ids": seq_val, "positions": positions}

    metrics = log_loss_report(y_val, proba, classes, **report_kwargs)
    baselines = {}
    for name, baseline in (
        ("marginal", MarginalModel()),
        ("previous_event", PreviousEventModel()),
    ):
        baseline.fit(splits["train"])
        baselines[name] = log_loss_report(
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
        return {
            k: round(v, 4)
            for k, v in metrics.items()
            if k.startswith(("log_loss", "n"))
        }

    return {
        "model": name,
        "minutes": round(minutes, 1),
        "metrics": view(result["metrics"]),
        "baselines": {k: view(v) for k, v in result["baselines"].items()},
        "per_class_cost": {
            k: round(v, 3) for k, v in result["metrics"]["per_class_cost"].items()
        },
    }


# --- cli ---
def main(argv: list[str] | None = None) -> None:
    """CLI: train one model (validation mode) or run the final test protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="catboost", help="see make_model()")
    parser.add_argument("--name", default=None, help="experiment name / output file")
    parser.add_argument("--params", default="{}", help="JSON dict of model kwargs")
    parser.add_argument("--n-val-sequences", type=int, default=500)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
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

    if args.test:
        if args.subsample is not None:
            raise SystemExit("--subsample makes no sense with --test")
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
        out = PREDICTIONS_DIR / f"{name}.csv"
        proba.to_csv(out, index_label="sequence_id")
        print(f"predictions for {len(proba)} test sequences -> {out}")

        if args.score_test:
            loss = score_test(proba)
            print("=" * 60)
            print(f"FINAL test Log Loss [{name}]: {loss:.4f}")
            print("(final evaluation only — do not tune against this number)")
            print("=" * 60)
        return

    df = load_histories()
    if args.subsample is not None:
        keep = df["sequence_id"].unique()[: args.subsample]
        df = df[df["sequence_id"].isin(keep)].reset_index(drop=True)
        print(f"subsampled to {len(keep)} sequences", flush=True)

    print(f"training {name} on {df['sequence_id'].nunique()} sequences ...", flush=True)
    t0 = time.time()
    result = run(model, df=df, n_val_sequences=args.n_val_sequences, seed=args.seed)
    summary = _summary(name, result, (time.time() - t0) / 60)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["metrics"], indent=2))
    print(json.dumps(summary["baselines"]["previous_event"], indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
