"""Training entry point: one place that composes the whole pipeline.

``main.py`` ties together every stage — data loading, optional preprocessing
(:mod:`eventflow.processing`), models (:mod:`eventflow.modeling`), and
evaluation (:mod:`eventflow.evaluate`) — so notebooks, scripts, and cluster
runs all share one protocol:

    load -> group split by sequence_id -> model.fit -> Log Loss report next
    to the spec baselines

Use it programmatically (:func:`run`, :func:`train`, :func:`tune`) or from the CLI::

    uv run python -m eventflow.main --model catboost
    uv run python -m eventflow.main --model marginal --subsample 500
    uv run python -m eventflow.main --model catboost \
        --params '{"n_lags": 8}' --name catboost_lag8
    uv run python -m eventflow.main --model gru --tune 30 --name gru-tune-00

The default mode is a validation experiment tracked to wandb (the experiment
log: metrics, curves, and the model's full configuration under ``params``).
``--tune N`` replaces the single run by an Optuna search of ``N`` trials over
the model's :data:`SEARCH_SPACES` entry, each trial a wandb run. ``--test``
switches to the final protocol: prepare the training and testing frames, fit
on all training sequences, predict the test prefixes
(``results/predictions/<name>.csv``) and — only with the explicit
``--score-test`` — read the test labels and print the final Log Loss.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd
import torch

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
from eventflow.utils import (
    SEED,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    WANDB_ENTITY,
    WANDB_PROJECT,
    load_env,
    set_seed,
)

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
    n_val_sequences: int = 500,
    early_stop_fraction: float = 0.05,
    test_min_position: int = TEST_MIN_POSITION,
    seed: int = SEED,
) -> dict:
    """One standard experiment: split -> fit -> report.

    Splits whole sequences (no leakage) and carves an early-stopping subset
    out of the training side; models preprocess their own inputs, fitted on
    the training split only. Fits ``model`` (default: CatBoost) and reports
    its Log Loss next to the marginal and previous-event baselines on
    identical rows.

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


def train(
    model: NextEventModel,
    name: str,
    df: pd.DataFrame,
    *,
    n_val_sequences: int = 500,
    seed: int = SEED,
    track: bool = True,
    group: str | None = None,
    project: str = WANDB_PROJECT,
    trial=None,
) -> dict:
    """One validation run of ``model`` on ``df``: fit, report, and — when
    ``track`` — log it to wandb as run ``name`` (in group ``group`` of
    ``project``).

    With an Optuna ``trial``, the model's early-stopping loss is reported
    every epoch and the trial is pruned (``optuna.TrialPruned``) once it stays
    clearly worse than the median trial. Returns the validation metrics.
    """
    if trial is not None:
        from optuna import TrialPruned  # optuna stays optional for plain runs

    tracker = (
        None
        if not track
        else tracker_start(
            name,
            {
                "protocol": "val",
                "model": type(model).__name__,
                "params": model.config,
                "seed": seed,
                "n_val_sequences": n_val_sequences,
                "n_sequences": int(df["sequence_id"].nunique()),
                "n_rows": len(df),
                "study": group,
                "trial": None if trial is None else trial.number,
            },
            group=group,
            project=project,
        )
    )
    epoch = 0
    # A trial is judged on its early-stopping loss only once the learning-rate
    # warm-up is over: a warm-up run looks bad early by design.
    warmup_epochs = (
        -(-model.epochs // 20)
        if getattr(model, "schedule", "constant") == "warmup_cosine"
        else 0
    )
    report_from = PRUNE_AFTER + warmup_epochs

    def sink(payload, step):
        """Streams the training curves to wandb; reports to a pruning trial."""
        nonlocal epoch
        if tracker:
            tracker.log(payload, step=step)
        if trial is not None and "train/holdout_loss" in payload:
            epoch += 1
            if epoch >= report_from:
                trial.report(payload["train/holdout_loss"], epoch)
                if trial.should_prune():
                    raise TrialPruned

    print(f"training {name} on {df['sequence_id'].nunique()} sequences ...", flush=True)
    t0 = time.time()
    model.logger = sink
    try:
        result = run(model, df=df, n_val_sequences=n_val_sequences, seed=seed)
        if not getattr(model, "history_live_", False):
            log_history(tracker, model)  # models that do not stream live (CatBoost)
        log_validation(tracker, result)
        log_features(tracker, model)
    finally:
        model.logger = None  # detach the sink; the fitted model stays tracker-free
        if tracker:
            tracker.finish()
        if torch.cuda.is_available():  # hand the GPU memory back between trials
            torch.cuda.empty_cache()

    metrics = {
        key: round(value, 4)
        for key, value in result["metrics"].items()
        if key != "per_class_cost"
    }
    print(f"{name} ({(time.time() - t0) / 60:.1f} min): {json.dumps(metrics)}")
    print(
        f"previous-event baseline: {result['baselines']['previous_event']['log_loss']:.4f}"
    )
    return metrics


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


# --- tracking ---
def tracker_start(
    name: str, config: dict, group: str | None = None, project: str = WANDB_PROJECT
):
    """Start a wandb run; degrade to no-op (warn once) when unavailable."""
    load_env()
    try:
        import wandb

        return wandb.init(
            project=project,
            entity=WANDB_ENTITY,
            name=name,
            group=group,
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
    """End-of-run validation report (baselines are not logged: run them as
    their own tracked runs)."""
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


# --- hyperparameter tuning ---
# Search space per model: parameter -> (low, high, kind[, choices]) with kind
# one of "int", "float", "float_log" (log-uniform) or "categorical" over
# ``choices`` (a boolean is a categorical over [True, False]).
_LAGGED_INPUTS = (
    None,
    None,
    "categorical",
    [("raw", "lags"), ("raw", "lags", "history")],
)
_SKIP_FIRST = (None, None, "categorical", [0, 50, 89])
_WINDOWS = (None, None, "categorical", [(10, 20, 50), (5, 20, 80), (10, 30, 100)])

SEARCH_SPACES: dict[str, dict[str, tuple]] = {
    "catboost": {
        "inputs": _LAGGED_INPUTS,
        "n_lags": (0, 60, "int"),
        "skip_first": _SKIP_FIRST,
        "window_sizes": _WINDOWS,
        "iterations": (500, 3000, "int"),
        "learning_rate": (0.02, 0.3, "float_log"),
        "depth": (4, 10, "int"),
        "l2_leaf_reg": (0.5, 20.0, "float_log"),
    },
    "mlp": {
        "inputs": _LAGGED_INPUTS,
        "n_lags": (0, 80, "int"),
        "skip_first": _SKIP_FIRST,
        "window_sizes": _WINDOWS,
        "hidden": (
            None,
            None,
            "categorical",
            [(128,), (256, 128), (512, 256), (512, 256, 128), (1024, 512)],
        ),
        "dropout": (0.0, 0.6, "float"),
        "lr": (3e-5, 1e-2, "float_log"),
        "weight_decay": (1e-7, 1e-1, "float_log"),
        "batch_size": (None, None, "categorical", [512, 1024, 4096, 16384]),
        "epochs": (15, 80, "int"),
        "patience": (3, 15, "int"),
    },
    "gru": {
        "inputs": (None, None, "categorical", [("raw",), ("raw", "history")]),
        "skip_first": _SKIP_FIRST,
        "window_sizes": _WINDOWS,
        "hidden": (None, None, "categorical", [32, 64, 128, 256, 512]),
        "layers": (1, 4, "int"),
        "emb_dim": (None, None, "categorical", [4, 8, 16, 32, 64]),
        "dropout": (0.0, 0.6, "float"),
        "lr": (3e-5, 1e-2, "float_log"),
        "weight_decay": (1e-7, 1e-1, "float_log"),
        "batch_size": (None, None, "categorical", [16, 32, 64, 128, 256]),
        "epochs": (20, 80, "int"),
        "patience": (3, 15, "int"),
        "schedule": (None, None, "categorical", ["constant", "warmup_cosine"]),
        "grad_clip": (None, None, "categorical", [0.0, 0.5, 1.0, 5.0]),
    },
    "transformer": {
        "inputs": _LAGGED_INPUTS,
        "n_lags": (0, 80, "int"),
        "skip_first": _SKIP_FIRST,
        "window_sizes": _WINDOWS,
        "d_model": (None, None, "categorical", [32, 64, 128, 256]),
        "layers": (1, 6, "int"),
        "heads": (None, None, "categorical", [2, 4, 8]),
        "dropout": (0.0, 0.6, "float"),
        "lr": (1e-5, 1e-2, "float_log"),
        "weight_decay": (1e-7, 1e-1, "float_log"),
        "batch_size": (None, None, "categorical", [16, 32, 64, 128]),
        "epochs": (15, 80, "int"),
        "patience": (3, 15, "int"),
        "schedule": (None, None, "categorical", ["constant", "warmup_cosine"]),
        "grad_clip": (None, None, "categorical", [0.0, 1.0]),
        "numeric_tokens": (None, None, "categorical", ["linear", "patch", "bins"]),
        "patch_len": (None, None, "categorical", [2, 4, 8, 16, 32]),
    },
}
PRUNE_AFTER = 5  # a neural trial may be pruned after this many epochs


def suggest(trial, space: dict[str, tuple]) -> dict:
    """Sample one point of a search space (see :data:`SEARCH_SPACES`)."""
    params = {}
    for name, (low, high, kind, *choices) in space.items():
        if kind == "int":
            params[name] = trial.suggest_int(name, low, high)
        elif kind == "float":
            params[name] = trial.suggest_float(name, low, high)
        elif kind == "float_log":
            params[name] = trial.suggest_float(name, low, high, log=True)
        elif kind == "categorical":
            # Sampled through their repr: Optuna's persistent storage only
            # supports str/int/float/bool/None choices, not tuples.
            keys = [repr(choice) for choice in choices[0]]
            sampled = trial.suggest_categorical(name, keys)
            params[name] = choices[0][keys.index(sampled)]
        else:
            raise ValueError(f"Unknown search kind {kind!r} for {name!r}")
    return params


def tune(
    model_name: str,
    df: pd.DataFrame,
    *,
    n_trials: int,
    study_name: str,
    seed: int = SEED,
    storage: str | None = None,
    n_val_sequences: int = 500,
    track: bool = True,
    project: str = WANDB_PROJECT,
    fixed: dict | None = None,
) -> dict:
    """Optuna search over ``SEARCH_SPACES[model_name]``: one validation run
    (:func:`train`) per trial, all on the same split (``seed``), minimized on
    the validation Log Loss.

    Each trial is a wandb run ``{study_name}-t{NN}`` in group ``study_name``
    (when ``track``). Neural trials report their early-stopping loss every
    epoch and are pruned once it stays clearly worse than the median trial
    (``PRUNE_AFTER`` epochs of warm-up); the validation split is scored only
    at the end, so pruning never looks at it. ``fixed`` are model kwargs held
    constant on top of the search (e.g. ``{"task_type": "GPU"}``); ``storage``
    (e.g. ``sqlite:///tune.db``) makes the study resumable.
    """
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler

    def objective(trial) -> float:
        params = suggest(trial, SEARCH_SPACES[model_name]) | (fixed or {})
        trial.set_user_attr("params", params)  # Optuna itself stores the keys
        metrics = train(
            make_model(model_name, **params),
            f"{study_name}-t{trial.number:02d}",
            df,
            seed=seed,
            n_val_sequences=n_val_sequences,
            track=track,
            group=study_name,
            project=project,
            trial=trial,
        )
        print(f"[trial {trial.number:02d}] log_loss={metrics['log_loss']:.4f} {params}")
        return metrics["log_loss"]

    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=seed),
        pruner=MedianPruner(n_warmup_steps=PRUNE_AFTER),
        study_name=study_name,
        storage=storage,
        load_if_exists=bool(storage),
    )
    # Cluster GPUs are shared with other jobs on the node: an out-of-memory
    # trial is recorded as failed and the search goes on.
    study.optimize(objective, n_trials=n_trials, catch=(torch.cuda.OutOfMemoryError,))
    best = study.best_trial
    best_params = best.user_attrs["params"]
    print(f"[best] trial {best.number:02d}: log_loss={best.value:.4f} {best_params}")
    return {
        "best_trial": best.number,
        "best_log_loss": best.value,
        "best_params": best_params,
    }


# --- cli ---
def main(argv: list[str] | None = None) -> None:
    """CLI: train one model (validation mode) or run the final test protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="catboost", help="see make_model()")
    parser.add_argument(
        "--name",
        default=None,
        help="run name (the wandb run); defaults to the model name. Name runs "
        "by what varies: catboost-lag10, catboost-time, gru-d128.",
    )
    parser.add_argument("--params", default="{}", help="JSON dict of model kwargs")
    parser.add_argument("--n-val-sequences", type=int, default=500)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--tune",
        type=int,
        default=0,
        metavar="N",
        help="tune the model with Optuna for N trials instead of one run; "
        "--name is the study name, --params hold kwargs fixed on top of the search",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="with --tune: Optuna storage URL (e.g. sqlite:///tune.db) to resume a study",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="skip wandb logging for this run",
    )
    parser.add_argument(
        "--project",
        default=WANDB_PROJECT,
        help="wandb project to log to (e.g. eventflow-tuning for sweeps)",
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

    if args.test:
        if args.subsample is not None:
            raise SystemExit("--subsample makes no sense with --test")
        test_name = f"{name}-test"
        config = {
            "protocol": "test",
            "model": args.model,
            "params": model.config,
            "seed": args.seed,
        }
        tracker = None if args.no_track else tracker_start(test_name, config)
        if tracker:
            model.logger = lambda payload, step: tracker.log(payload, step=step)

        histories, test = load_histories(), pd.read_csv(TEST_DATA_PATH)
        print(
            f"final protocol [{name}]: fitting on {histories['sequence_id'].nunique()} "
            f"sequences, predicting {test['sequence_id'].nunique()} test prefixes ...",
            flush=True,
        )
        t0 = time.time()
        proba = run_test(model, histories, test, seed=args.seed)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = PREDICTIONS_DIR / f"{test_name}.csv"
        proba.to_csv(out, index_label="sequence_id")
        print(f"predictions for {len(proba)} test sequences -> {out}")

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

    if args.tune:
        tune(
            args.model,
            df,
            n_trials=args.tune,
            study_name=name,
            seed=args.seed,
            storage=args.storage,
            n_val_sequences=args.n_val_sequences,
            track=not args.no_track,
            project=args.project,
            fixed=json.loads(args.params),
        )
        return

    train(
        model,
        name,
        df,
        n_val_sequences=args.n_val_sequences,
        seed=args.seed,
        track=not args.no_track,
        project=args.project,
    )


if __name__ == "__main__":
    main()
