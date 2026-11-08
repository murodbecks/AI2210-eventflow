"""End-to-end experiment runner: framing -> features -> model -> metrics -> wandb.

One experiment = one :class:`~eventflow.config.ExperimentConfig`. The runner
keeps the protocol identical across runs so results are comparable:

1. group split of sequences (whole histories; no leakage),
2. optional sensor-dropout masking on *raw training rows only* (simulates the
   hollow tail of recursive rollouts),
3. one cached feature build over the full data (features are causal, so
   building before splitting is safe — groupby guarantees no
   cross-sequence mixing),
4. transitions for training (min_position, stride) and validation (all
   positions; final and test-like transitions scored separately),
5. fit with early stopping on a small eval subset drawn from *training*
   sequences (the validation fold is never used for tuning-adjacent
   decisions); the same eval subset fits the calibration temperature,
6. metrics (raw + calibrated), baselines, error analysis, feature importance
   and optional rollout evaluation, logged to wandb (falls back to disabled
   mode when wandb cannot init).

Run the same config under several seeds (the split, eval subset and model
seed all change) and aggregate with :func:`summarize_seeds` to see whether a
difference between experiments is bigger than seed noise.
"""

import hashlib
import logging
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.calibration import apply_temperature, fit_temperature
from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.features import SENSOR_COLUMNS, build_features_cached
from eventflow.forecasting import EventSynthesizer, rollout_evaluation
from eventflow.framing import make_transitions
from eventflow.models.catboost_model import CatBoostNextEvent
from eventflow.utils import TRAIN_DATA_PATH, set_seed, timestamp
from eventflow.validation import (
    TEST_MIN_POSITION,
    confusion_counts,
    constant_baseline,
    log_loss_report,
    loss_by_position,
    previous_event_baseline,
    split_sequences,
)

logger = logging.getLogger(__name__)

WANDB_PROJECT = "eventflow"

# Metrics aggregated across seeds by summarize_seeds (missing ones are skipped).
SUMMARY_METRICS: tuple[str, ...] = (
    "log_loss_test_like",
    "log_loss_test_like_calibrated",
    "log_loss_final",
    "log_loss_final_calibrated",
    "log_loss",
    "log_loss_calibrated",
    "best_iteration",
    "temperature",
)


def _resolve_path(path: str) -> Path:
    """Find a data path whether the cwd is the repo root or ``notebooks/``."""
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parent.parent / candidate


@dataclass
class ExperimentResult:
    """Everything needed to inspect or log one finished experiment."""

    config: ExperimentConfig
    metrics: dict
    classes: list[str]
    run_id: str = ""
    model: object | None = None
    temperature: float = 1.0
    model_path: str | None = None
    feature_importance: pd.Series | None = None
    val_predictions: pd.DataFrame | None = None
    val_y: pd.Series | None = None
    val_is_final: pd.Series | None = None
    val_positions: pd.Series | None = None
    baselines: dict = field(default_factory=dict)
    error_analysis: dict = field(default_factory=dict)
    rollout: dict | None = None


def make_model(config: ExperimentConfig):
    if config.model_name == "catboost":
        return CatBoostNextEvent(random_seed=config.seed, **config.model)
    raise ValueError(f"Unknown model_name: {config.model_name}")


def make_run_id() -> str:
    """Unique per-run id: GST timestamp plus a short random suffix.

    The suffix keeps ids unique when several runs start within one second.
    Only letters, digits, ``_`` and ``-``, so it is a valid wandb run id.
    """
    return f"{timestamp()}-{secrets.token_hex(3)}"


def apply_sensor_dropout(
    df: pd.DataFrame, config: ExperimentConfig, train_ids: list[str]
) -> pd.DataFrame:
    """NaN out raw sensors at the tail of some training sequences.

    Masking happens *before* feature building so rolling sensor statistics
    are computed exactly as they will be during a recursive rollout: the
    current values vanish first, window means go stale, then NaN as the
    window slides past the boundary.
    """
    if config.sensor_dropout <= 0.0:
        return df
    rng = np.random.default_rng(config.seed)
    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    result = df.copy()
    is_train = result["sequence_id"].isin(set(train_ids))
    lengths = result.groupby("sequence_id")["event_index"].transform("max")

    chosen = rng.choice(
        train_ids, size=int(config.sensor_dropout * len(train_ids)), replace=False
    )
    is_chosen = result["sequence_id"].isin(set(chosen))
    in_tail = result["event_index"] > (lengths - config.sensor_dropout_length)
    result.loc[(is_train & is_chosen & in_tail).to_numpy(), sensor_cols] = np.nan
    n_affected = int((is_chosen & in_tail & is_train).sum())
    logger.info(
        "Sensor dropout: masked %d tail rows across %d/%d train sequences",
        n_affected,
        len(chosen),
        len(train_ids),
    )
    return result


def resolve_feature_config(
    config: ExperimentConfig, classes: list[str]
) -> FeatureConfig:
    """The experiment's FeatureConfig with the global class list pinned."""
    return FeatureConfig(
        **{
            **config.features.__dict__,
            "event_classes": tuple(classes),
            "cache_dir": str(_resolve_path(config.features.cache_dir)),
        }
    )


def build_experiment_features(
    df: pd.DataFrame,
    config: ExperimentConfig,
    feature_config: FeatureConfig,
    train_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply sensor dropout to training rows, then build (cached) features.

    Returns ``(masked_df, features)``; both are aligned 1:1 with ``df``.
    """
    masked_df = apply_sensor_dropout(df, config, train_ids)
    # The data fingerprint ignores sensor values, so the token must pin down
    # exactly which rows were masked: the dropout settings, the seed and the
    # set of training sequences eligible for masking.
    ids_digest = hashlib.sha1(",".join(sorted(train_ids)).encode()).hexdigest()[:10]
    token = (
        f"dropout{config.sensor_dropout}-{config.sensor_dropout_length}-{config.seed}"
        f"-{ids_digest}"
    )
    features = build_features_cached(
        masked_df,
        feature_config,
        cache_token=token if config.sensor_dropout > 0 else "",
    )
    return masked_df, features


def split_fit_eval(
    train_ids: list[str], eval_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Hold out a fraction of *training* sequences for early stopping."""
    rng = np.random.default_rng(seed + 1)
    n_eval = max(1, int(eval_fraction * len(train_ids)))
    eval_ids = list(rng.choice(train_ids, size=n_eval, replace=False))
    eval_set = set(eval_ids)
    fit_ids = [s for s in train_ids if s not in eval_set]
    return fit_ids, eval_ids


def fit_with_early_stopping(
    config: ExperimentConfig,
    features: pd.DataFrame,
    source: pd.DataFrame,
    train_ids: list[str],
    classes: list[str],
):
    """Fit on most training sequences, early-stop on the rest, fit temperature.

    Returns ``(model, temperature)``. The temperature is 1.0 when
    ``config.calibrate`` is off.
    """
    fit_ids, eval_ids = split_fit_eval(train_ids, config.eval_fraction, config.seed)
    X_fit, y_fit, _, _ = make_transitions(
        features,
        source,
        sequence_ids=fit_ids,
        min_position=config.min_position,
        stride=config.stride,
    )
    X_eval, y_eval, _, _ = make_transitions(
        features,
        source,
        sequence_ids=eval_ids,
        min_position=config.min_position,
        stride=config.stride,
    )
    model = make_model(config).fit(X_fit, y_fit, X_eval, y_eval)
    temperature = 1.0
    if config.calibrate:
        temperature = fit_temperature(model.predict_proba(X_eval), y_eval, classes)
    return model, temperature


def _baselines(
    source: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    positions: pd.Series,
    classes: list[str],
) -> dict:
    """Constant-marginal and previous-event baselines, overall and test-like."""
    train_pairs = pd.DataFrame(
        {
            "previous": source.loc[X_train.index, "event_type"].to_numpy(),
            "next": y_train.to_numpy(),
        }
    )
    previous_val = source.loc[X_val.index, "event_type"]
    like = (positions >= TEST_MIN_POSITION).to_numpy()
    baselines = {
        "constant_marginal": constant_baseline(y_train, y_val, classes),
        "previous_event": previous_event_baseline(
            y_val, previous_val, train_pairs, classes
        ),
    }
    if like.any():
        baselines["constant_marginal_test_like"] = constant_baseline(
            y_train, y_val[like], classes
        )
        baselines["previous_event_test_like"] = previous_event_baseline(
            y_val[like], previous_val[like], train_pairs, classes
        )
    return baselines


def _wandb_init(config: ExperimentConfig, run_id: str, job_type: str = "experiment"):
    if not config.use_wandb:
        return None
    try:
        import wandb

        return wandb.init(
            project=WANDB_PROJECT,
            id=run_id,
            name=f"{config.name}-{run_id}",
            group=config.group,
            job_type=job_type,
            config=config.to_dict() | {"run_id": run_id},
            tags=list(config.tags) or None,
            reinit=True,
        )
    except Exception as exc:  # wandb may fail for many reasons; never block training  # noqa: BLE001
        logger.warning("wandb unavailable (%s); logging disabled.", exc)
        return None


def _is_scalar(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _log_to_wandb(run, result: ExperimentResult) -> None:
    import wandb

    scalars = {k: v for k, v in result.metrics.items() if _is_scalar(v)}
    scalars |= {f"baseline/{k}": v for k, v in result.baselines.items()}
    per_class = result.error_analysis.get("per_class_cost")
    if per_class is not None:
        scalars |= {f"per_class_cost/{k}": v for k, v in per_class.items()}
    if result.rollout is not None:
        scalars |= {f"rollout/{k}": v for k, v in result.rollout["metrics"].items()}
        run.log({"rollout/per_horizon_ll": result.rollout["per_horizon_ll"]})
    run.log(scalars)

    tables = {}
    if result.feature_importance is not None:
        top = result.feature_importance.head(25)
        tables["feature_importance"] = top.rename_axis("feature").reset_index()
    by_position = result.error_analysis.get("loss_by_position")
    if by_position is not None:
        tables["loss_by_position"] = by_position
    confusion = result.error_analysis.get("confusion")
    if confusion is not None:
        tables["confusion"] = confusion.reset_index()
    if per_class is not None:
        tables["per_class_cost"] = (
            per_class.rename("cost").rename_axis("true_class").reset_index()
        )
    run.log({name: wandb.Table(dataframe=frame) for name, frame in tables.items()})
    run.summary.update(scalars)


def run_experiment(
    config: ExperimentConfig, df: pd.DataFrame | None = None
) -> ExperimentResult:
    """Run one experiment end-to-end and return its result object."""
    run_id = make_run_id()
    set_seed(config.seed)
    if df is None:
        df = pd.read_csv(_resolve_path(TRAIN_DATA_PATH))

    if config.sequence_subsample is not None:
        # Fixed subsample (independent of the experiment seed) so seed runs
        # differ only in split/model randomness, not in which data exists.
        rng = np.random.default_rng(0)
        keep = rng.choice(
            df["sequence_id"].unique(),
            size=config.sequence_subsample,
            replace=False,
        )
        df = df[df["sequence_id"].isin(set(keep))].reset_index(drop=True)

    train_ids, val_ids = split_sequences(
        df["sequence_id"], config.n_val_sequences, config.seed
    )
    classes = sorted(df["event_type"].unique().tolist())
    feature_config = resolve_feature_config(config, classes)
    masked_df, features = build_experiment_features(
        df, config, feature_config, train_ids
    )

    X_train, y_train, _, _ = make_transitions(
        features,
        masked_df,
        sequence_ids=train_ids,
        min_position=config.min_position,
        stride=config.stride,
    )
    X_val, y_val, is_final, _ = make_transitions(
        features, masked_df, sequence_ids=val_ids, min_position=0
    )
    positions = masked_df.loc[X_val.index, "event_index"]

    model, temperature = fit_with_early_stopping(
        config, features, masked_df, train_ids, classes
    )
    raw_proba = model.predict_proba(X_val)
    report = log_loss_report(y_val, raw_proba, classes, is_final, positions)
    val_proba = raw_proba
    if config.calibrate:
        val_proba = apply_temperature(raw_proba, temperature)
        calibrated = log_loss_report(y_val, val_proba, classes, is_final, positions)
        report |= {
            f"{key}_calibrated": calibrated[key]
            for key in ("log_loss", "log_loss_final", "log_loss_test_like")
            if key in calibrated
        }
        # Per-class costs follow the probabilities actually reported.
        report["per_class_cost"] = calibrated["per_class_cost"]
    report["temperature"] = temperature
    if getattr(model, "best_iteration_", None) is not None:
        report["best_iteration"] = model.best_iteration_
    report["seed"] = config.seed

    baselines = _baselines(
        masked_df, X_train, y_train, X_val, y_val, positions, classes
    )
    error_analysis = {
        "per_class_cost": pd.Series(report["per_class_cost"]),
        "loss_by_position": loss_by_position(y_val, val_proba, classes, positions),
        "confusion": confusion_counts(y_val, val_proba, classes),
    }

    result = ExperimentResult(
        config=config,
        metrics=report,
        classes=classes,
        run_id=run_id,
        model=model,
        temperature=temperature,
        val_predictions=val_proba,
        val_y=y_val,
        val_is_final=is_final,
        val_positions=positions,
        baselines=baselines,
        error_analysis=error_analysis,
    )
    if hasattr(model, "feature_importance"):
        result.feature_importance = model.feature_importance()

    if config.save_model and hasattr(model, "save"):
        path = _resolve_path(config.model_dir) / f"{config.name}-{run_id}.cbm"
        model.save(
            path,
            extra={
                "run_id": run_id,
                "experiment": config.name,
                "temperature": temperature,
                "feature_config": feature_config.cache_key_fields(),
            },
        )
        result.model_path = str(path)

    if config.rollout is not None:
        synthesizer = EventSynthesizer.from_train_df(
            masked_df[masked_df["sequence_id"].isin(train_ids)], seed=config.seed
        )
        rollout_params = dict(config.rollout)
        rollout_params.setdefault("horizon", 20)
        rollout_params.setdefault("n_samples", 3)
        rollout_params.setdefault("temperature", 1.0)
        rollout_params.setdefault("max_prefixes", 100)
        result.rollout = rollout_evaluation(
            masked_df,
            model,
            feature_config,
            synthesizer,
            sequence_ids=val_ids,
            seed=config.seed,
            **rollout_params,
        )

    run = _wandb_init(config, run_id)
    if run is not None:
        _log_to_wandb(run, result)
        run.finish()

    logger.info(
        "[%s seed=%d %s] test_like=%.4f (cal %.4f) final=%.4f all=%.4f "
        "| prev-event %.4f, constant %.4f | T=%.3f best_iter=%s%s",
        config.name,
        config.seed,
        run_id,
        report.get("log_loss_test_like", float("nan")),
        report.get("log_loss_test_like_calibrated", float("nan")),
        report.get("log_loss_final", float("nan")),
        report["log_loss"],
        baselines.get("previous_event_test_like", float("nan")),
        baselines.get("constant_marginal_test_like", float("nan")),
        temperature,
        report.get("best_iteration"),
        (
            f" [{model.task_type_resolved_}]"
            if getattr(model, "task_type_resolved_", "")
            else ""
        ),
    )
    return result


def run_seeds(
    config: ExperimentConfig,
    seeds: list[int],
    df: pd.DataFrame | None = None,
    group: str | None = None,
) -> list[ExperimentResult]:
    """Run ``config`` once per seed; all runs share one wandb group."""
    if df is None:
        df = pd.read_csv(_resolve_path(TRAIN_DATA_PATH))
    group = group or f"{config.name}-{make_run_id()}"
    return [
        run_experiment(replace(config, seed=seed, group=group), df=df) for seed in seeds
    ]


def results_table(results: list[ExperimentResult]) -> pd.DataFrame:
    """Compact per-run comparison table (for notebooks/reports)."""
    rows = []
    for result in results:
        row = {
            "name": result.config.name,
            "seed": result.config.seed,
            "run_id": result.run_id,
            "log_loss_test_like": result.metrics.get("log_loss_test_like", np.nan),
            "log_loss_test_like_cal": result.metrics.get(
                "log_loss_test_like_calibrated", np.nan
            ),
            "log_loss_final": result.metrics.get("log_loss_final", np.nan),
            "log_loss": result.metrics["log_loss"],
            "T": result.temperature,
            "best_iter": result.metrics.get("best_iteration", np.nan),
            "prev_event_test_like": result.baselines.get(
                "previous_event_test_like", np.nan
            ),
        }
        if result.rollout is not None:
            row |= {f"roll/{k}": v for k, v in result.rollout["metrics"].items()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def summarize_seeds(results: list[ExperimentResult]) -> pd.DataFrame:
    """Mean and standard deviation of key metrics per experiment across seeds.

    Columns are ``<metric>_mean`` / ``<metric>_std`` plus ``n_seeds``;
    experiments keep the order in which they first appear in ``results``.
    """
    records = []
    for result in results:
        record = {"name": result.config.name}
        for metric in SUMMARY_METRICS:
            if metric in result.metrics:
                record[metric] = float(result.metrics[metric])
        records.append(record)
    frame = pd.DataFrame(records)
    order = list(dict.fromkeys(frame["name"]))
    grouped = frame.groupby("name", sort=False)
    metrics = [m for m in SUMMARY_METRICS if m in frame.columns]
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_seeds", grouped.size())
    return summary.loc[order]
