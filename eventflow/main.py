"""Training entry point: one place that composes the whole pipeline.

``main.py`` ties together data loading, models (:mod:`eventflow.modeling`),
evaluation (:mod:`eventflow.evaluate`) and wandb tracking, so notebooks,
scripts and cluster runs share one protocol::

    load -> split whole sequences -> model.fit -> Log Loss report

Use it programmatically or from the CLI::

    uv run python -m eventflow.main --model catboost                      # validation run
    uv run python -m eventflow.main --model marginal --subsample 500 --n-val-sequences 50
    uv run python -m eventflow.main --model catboost --params '{"n_lags": 8}' --name catboost_lag8
    uv run python -m eventflow.main --model gru --tune 30 --name gru-tune-00
    uv run python -m eventflow.main --model transformer --rollout 30 \\
        --params '{"inputs": ["lags", "window_shares", "streaks"]}' --name transformer-gen
    uv run python -m eventflow.main --model catboost --test               # final: test predictions
    uv run python -m eventflow.main --model catboost --test --score-test  # + final test Log Loss

Every run is tracked to wandb — the experiment log: curves, metrics and the
model's configuration — unless ``--no-track`` is given. Four protocols:

- :func:`train` — one validation run: fit on the training split, report Log
  Loss on the held-out split.
- :func:`tune` — an Optuna search over ``SEARCH_SPACES``, each trial one run.
- :func:`generate` — a validation run plus the rollout analysis on its
  held-out prefixes (``--rollout``).
- :func:`predict_test` — the final protocol: fit on all training sequences and
  predict the test prefixes. The test labels are read only with ``--score-test``.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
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
from eventflow.rollout import (
    check_rollable,
    example_table,
    generation_diagnostics,
    rollout,
    split_prefixes,
)
from eventflow.utils import (
    SEED,
    TEST_DATA_PATH,
    TEST_LABELS_PATH,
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
def split_frames(
    df: pd.DataFrame,
    n_val_sequences: int = 500,
    early_stop_fraction: float = 0.05,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """The standard split: three disjoint sets of whole sequences — ``train``,
    ``early_stop`` (drives early stopping; carved out of the training side)
    and ``val`` (only ever scored)."""
    train_ids, val_ids = split_sequences(df["sequence_id"], n_val_sequences, seed)
    n_early_stop = max(1, int(early_stop_fraction * len(train_ids)))
    fit_ids, early_stop_ids = split_sequences(
        pd.Series(train_ids), n_early_stop, seed + 1
    )
    return {
        "train": df[df["sequence_id"].isin(fit_ids)],
        "early_stop": df[df["sequence_id"].isin(early_stop_ids)],
        "val": df[df["sequence_id"].isin(val_ids)],
    }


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

    Whole sequences go to the train, early-stop and validation sets (no
    leakage); the model preprocesses its own inputs, fitted on the training
    split only. Fits ``model`` (default: CatBoost) and reports its Log Loss
    next to the marginal and previous-event baselines on identical rows.

    Returns ``{"model", "metrics", "baselines", "classes", "splits"}``.
    """
    if df is None:
        df = load_histories()
    set_seed(seed)
    splits = split_frames(
        df, n_val_sequences, early_stop_fraction=early_stop_fraction, seed=seed
    )
    val = splits["val"].reset_index(drop=True)
    classes = sorted(df["event_type"].unique().tolist())
    model = model if model is not None else CatBoostNextEvent()
    model.fit(splits["train"], eval_histories=splits["early_stop"])

    y_val = next_event_type(val)
    rows = {
        "sequence_ids": val["sequence_id"],
        "positions": val["event_index"],
        "test_min_position": test_min_position,
    }

    def report(fitted: NextEventModel) -> dict:
        proba = fitted.predict_proba(val).reset_index(drop=True)
        return validation_report(y_val, proba, classes, **rows)

    baselines = {"marginal": MarginalModel(), "previous_event": PreviousEventModel()}
    return {
        "model": model,
        "metrics": report(model),
        "baselines": {
            name: report(baseline.fit(splits["train"]))
            for name, baseline in baselines.items()
        },
        "classes": classes,
        "splits": splits,
    }


def run_test(
    model: NextEventModel,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    early_stop_fraction: float = 0.05,
    seed: int = SEED,
) -> pd.DataFrame:
    """Fit on ALL training sequences, predict the test prefixes.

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
    """Start a wandb run; without wandb (no key, no network) carry on untracked."""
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
    except Exception as exc:  # noqa: BLE001 -- tracking must never block training
        print(f"wandb unavailable ({exc}); continuing untracked.")
        return None


@contextmanager
def tracked(
    model: NextEventModel,
    name: str,
    config: dict,
    *,
    track: bool = True,
    project: str = WANDB_PROJECT,
    group: str | None = None,
    trial=None,
):
    """A wandb run that lasts for the ``with`` block, with ``model`` streaming
    its training curves into it. The block gets the tracker — ``None`` when
    ``track`` is off or wandb is unavailable.

    Under Optuna (``trial``) the model's early-stopping loss is reported every
    epoch, and the trial is pruned once it stays clearly worse than the median
    trial. The run is finished and the model left clean however the block ends.
    """
    tracker = (
        tracker_start(name, config, group=group, project=project) if track else None
    )
    if trial is not None:
        from optuna import TrialPruned  # optuna stays optional for plain runs

    epoch = 0
    # A trial is judged only once the learning-rate warm-up is over: a warm-up
    # run looks bad early by design.
    report_from = PRUNE_AFTER + (
        -(-getattr(model, "epochs", 0) // 20)
        if getattr(model, "schedule", "constant") == "warmup_cosine"
        else 0
    )

    def sink(payload, step):
        nonlocal epoch
        if tracker:
            tracker.log(payload, step=step)
        if trial is not None and "train/holdout_loss" in payload:
            epoch += 1
            if epoch >= report_from:
                trial.report(payload["train/holdout_loss"], epoch)
                if trial.should_prune():
                    raise TrialPruned

    model.logger = sink
    try:
        yield tracker
    finally:
        model.logger = None  # detach the sink; the fitted model stays tracker-free
        if tracker:
            tracker.finish()
        if torch.cuda.is_available():  # hand the GPU memory back between trials
            torch.cuda.empty_cache()


def run_config(
    model: NextEventModel,
    df: pd.DataFrame,
    n_val_sequences: int,
    seed: int,
    group: str | None = None,
    trial=None,
) -> dict:
    """What a validation run records about itself (the wandb ``config``)."""
    return {
        "protocol": "val",
        "model": type(model).__name__,
        "params": model.config,
        "seed": seed,
        "n_val_sequences": n_val_sequences,
        "n_sequences": int(df["sequence_id"].nunique()),
        "n_rows": len(df),
        "study": group,
        "trial": None if trial is None else trial.number,
    }


def log_run(tracker, model: NextEventModel, result: dict) -> None:
    """Log a finished validation run: its training curves (replayed from
    ``history_`` for models that cannot stream them, like CatBoost), the
    validation report with its per-class costs, and — for models that have
    them — the feature importances."""
    if not tracker:
        return
    if not getattr(model, "history_live_", False):
        history = getattr(model, "history_", {})
        curves: dict[int, dict] = {}  # one payload per step, in step order
        for step, loss in enumerate(history.get("train", [])):
            curves.setdefault(step, {})["train/loss"] = loss
        marks = history.get("holdout_steps", range(len(history.get("holdout", []))))
        for step, loss in zip(marks, history.get("holdout", [])):
            curves.setdefault(step, {})["train/holdout_loss"] = loss
        for step in sorted(curves):
            tracker.log(curves[step], step=step)
    metrics = result["metrics"]
    tracker.log(
        {
            "val/log_loss": metrics["log_loss"],
            "val/log_loss_last": metrics.get("log_loss_last"),
            "val/accuracy": metrics["accuracy"],
            "val/f1_macro": metrics["f1_macro"],
            **{
                f"features/class_cost_{cls}": cost
                for cls, cost in metrics["per_class_cost"].items()
            },
        }
    )
    if hasattr(model, "feature_importance"):
        import wandb

        top = model.feature_importance().head(20)
        table = wandb.Table(
            columns=["feature", "importance"],
            data=[(feature, round(float(value), 3)) for feature, value in top.items()],
        )
        tracker.log(
            {
                "features/importance": wandb.plot.bar(
                    table, "feature", "importance", title="feature importance"
                )
            }
        )


# --- protocols ---
def report_run(name: str, started: float, result: dict) -> dict:
    """Print a finished run's validation numbers and return them, rounded."""
    metrics = {
        key: round(value, 4)
        for key, value in result["metrics"].items()
        if key != "per_class_cost"
    }
    print(f"{name} ({(time.time() - started) / 60:.1f} min): {json.dumps(metrics)}")
    print(
        f"previous-event baseline: {result['baselines']['previous_event']['log_loss']:.4f}"
    )
    return metrics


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
    ``project``). Returns the validation metrics.
    """
    config = run_config(model, df, n_val_sequences, seed, group=group, trial=trial)
    print(f"training {name} on {df['sequence_id'].nunique()} sequences ...", flush=True)
    started = time.time()
    with tracked(
        model, name, config, track=track, project=project, group=group, trial=trial
    ) as tracker:
        result = run(model, df=df, n_val_sequences=n_val_sequences, seed=seed)
        log_run(tracker, model, result)
    return report_run(name, started, result)


def predict_test(
    model: NextEventModel,
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    score: bool = False,
    labels_path: str | Path = TEST_LABELS_PATH,
    seed: int = SEED,
    track: bool = True,
    project: str = WANDB_PROJECT,
) -> dict:
    """The final protocol: fit on all training sequences, predict the test
    prefixes, write ``results/predictions/<name>-test.csv``.

    With ``score`` the test labels are read for the final Log Loss
    (``test/log_loss`` in wandb) — final evaluation only, never a decision.
    Returns ``{"path", "log_loss"}``; ``log_loss`` is ``None`` unless scored.
    """
    config = {
        "protocol": "test",
        "model": type(model).__name__,
        "params": model.config,
        "seed": seed,
    }
    print(
        f"final protocol [{name}]: fitting on {train['sequence_id'].nunique()} "
        f"sequences, predicting {test['sequence_id'].nunique()} test prefixes ...",
        flush=True,
    )
    started, loss = time.time(), None
    with tracked(
        model, f"{name}-test", config, track=track, project=project
    ) as tracker:
        proba = run_test(model, train, test, seed=seed)
        if score:
            loss = score_test(proba, labels_path)
            if tracker:
                tracker.log({"test/log_loss": loss})

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out = PREDICTIONS_DIR / f"{name}-test.csv"
    proba.to_csv(out, index_label="sequence_id")
    print(
        f"predictions for {len(proba)} test sequences -> {out} "
        f"({(time.time() - started) / 60:.1f} min)",
        flush=True,
    )
    if loss is not None:
        print("=" * 60)
        print(f"FINAL test Log Loss [{name}-test]: {loss:.4f}")
        print("(final evaluation only — do not tune against this number)")
        print("=" * 60)
    return {"path": out, "log_loss": loss}


def generate(
    model: NextEventModel,
    name: str,
    df: pd.DataFrame,
    *,
    steps: int,
    n_samples: int = 10,
    n_val_sequences: int = 500,
    seed: int = SEED,
    track: bool = True,
    project: str = WANDB_PROJECT,
) -> dict:
    """A validation run of ``model`` as a generator, plus the rollout analysis
    on its held-out prefixes: ``n_samples`` continuations of ``steps`` events
    sampled from every held-out prefix and scored against the real ones
    (``gen/*``). Returns ``{"generated", "real", "examples", "diagnostics",
    "val"}``.
    """
    check_rollable(model)  # before training, not after an hour of it
    config = run_config(model, df, n_val_sequences, seed)
    print(f"training {name} on {df['sequence_id'].nunique()} sequences ...", flush=True)
    started = time.time()
    with tracked(model, name, config, track=track, project=project) as tracker:
        result = run(model, df=df, n_val_sequences=n_val_sequences, seed=seed)
        log_run(tracker, model, result)
        val = report_run(name, started, result)

        prefixes, real = split_prefixes(result["splits"]["val"], steps, seed=seed)
        print(
            f"rolling out {n_samples} x {steps} events from "
            f"{prefixes['sequence_id'].nunique()} held-out prefixes ...",
            flush=True,
        )
        generated = rollout(
            model, prefixes, steps=steps, n_samples=n_samples, seed=seed
        )
        examples = example_table(prefixes, generated, real)
        diagnostics = generation_diagnostics(generated, real)
        if tracker:
            tracker.log({f"gen/{key}": value for key, value in diagnostics.items()})
            tracker.log({"gen/examples": examples})

    print(
        "generation diagnostics:",
        json.dumps({key: round(value, 4) for key, value in diagnostics.items()}),
    )
    for _, row in examples.head(3).iterrows():
        pad = " " * len(row["sequence_id"])
        print(f"{row['sequence_id']} | prefix: {row['prefix']}")
        print(f"{pad} | real:    {row['real']}")
        for sample in range(min(2, n_samples)):
            print(f"{pad} | sample {sample}: {row[f'generated_{sample}']}")
    return {
        "generated": generated,
        "real": real,
        "examples": examples,
        "diagnostics": diagnostics,
        "val": val,
    }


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
    """CLI: one validation run, a tuning study, the rollout analysis, or the final protocol."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
        "--rollout",
        type=int,
        default=0,
        metavar="N",
        help="generative analysis: after the validation run, sample N-event "
        "continuations from every held-out prefix and score them against the real ones",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="with --rollout: continuations sampled per held-out prefix",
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
    track, project = not args.no_track, args.project

    if args.test:
        if args.subsample is not None:
            raise SystemExit("--subsample makes no sense with --test")
        if args.rollout:
            raise SystemExit(
                "--rollout starts from held-out training prefixes; it does not apply to --test"
            )
        predict_test(
            model,
            name,
            load_histories(),
            pd.read_csv(TEST_DATA_PATH),
            score=args.score_test,
            seed=args.seed,
            track=track,
            project=project,
        )
        return

    df = load_histories()
    if args.subsample is not None:
        keep = df["sequence_id"].unique()[: args.subsample]
        df = df[df["sequence_id"].isin(keep)].reset_index(drop=True)
        print(f"subsampled to {len(keep)} sequences", flush=True)

    if args.rollout:
        generate(
            model,
            name,
            df,
            steps=args.rollout,
            n_samples=args.samples,
            n_val_sequences=args.n_val_sequences,
            seed=args.seed,
            track=track,
            project=project,
        )
    elif args.tune:
        tune(
            args.model,
            df,
            n_trials=args.tune,
            study_name=name,
            seed=args.seed,
            storage=args.storage,
            n_val_sequences=args.n_val_sequences,
            track=track,
            project=project,
            fixed=json.loads(args.params),
        )
    else:
        train(
            model,
            name,
            df,
            n_val_sequences=args.n_val_sequences,
            seed=args.seed,
            track=track,
            project=project,
        )


if __name__ == "__main__":
    main()
