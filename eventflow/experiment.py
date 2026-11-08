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
   positions; final transitions scored separately),
5. fit with early stopping on a small eval subset drawn from *training*
   sequences (the validation fold is never used for tuning-adjacent
   decisions),
6. metrics + feature importance + optional rollout evaluation, logged to
   wandb (falls back to disabled mode when wandb cannot init).
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.features import SENSOR_COLUMNS, build_features_cached
from eventflow.forecasting import EventSynthesizer, rollout_evaluation
from eventflow.framing import make_transitions
from eventflow.models.catboost_model import CatBoostNextEvent
from eventflow.utils import TRAIN_DATA_PATH, set_seed
from eventflow.validation import (
    constant_baseline,
    log_loss_report,
    split_sequences,
)

logger = logging.getLogger(__name__)

WANDB_PROJECT = "eventflow"


def _resolve_path(path: str) -> Path:
    """Find a data path whether the cwd is the repo root or ``notebooks/``."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    return Path(__file__).resolve().parent.parent / candidate


@dataclass
class ExperimentResult:
    """Everything needed to inspect or log one finished experiment."""

    config: ExperimentConfig
    metrics: dict
    classes: list[str]
    model: object | None = None
    feature_importance: pd.Series | None = None
    val_predictions: pd.DataFrame | None = None
    val_y: pd.Series | None = None
    val_is_final: pd.Series | None = None
    baselines: dict = field(default_factory=dict)
    rollout: dict | None = None


def make_model(config: ExperimentConfig):
    if config.model_name == "catboost":
        return CatBoostNextEvent(random_seed=config.seed, **config.model)
    raise ValueError(f"Unknown model_name: {config.model_name}")


def _apply_sensor_dropout(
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


def _wandb_init(config: ExperimentConfig):
    if not config.use_wandb:
        return None
    try:
        import wandb

        return wandb.init(
            project=WANDB_PROJECT,
            name=config.name,
            config=config.to_dict(),
            tags=list(config.tags) or None,
            reinit=True,
        )
    except Exception as exc:  # wandb may fail for many reasons; never block training  # noqa: BLE001
        logger.warning("wandb unavailable (%s); logging disabled.", exc)
        return None


def run_experiment(
    config: ExperimentConfig, df: pd.DataFrame | None = None
) -> ExperimentResult:
    """Run one experiment end-to-end and return its result object."""
    set_seed(config.seed)
    if df is None:
        df = pd.read_csv(_resolve_path(TRAIN_DATA_PATH))

    if config.sequence_subsample is not None:
        rng = np.random.default_rng(config.seed)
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
    feature_config: FeatureConfig = FeatureConfig(
        **{
            **config.features.__dict__,
            "event_classes": tuple(classes),
            "cache_dir": str(_resolve_path(config.features.cache_dir)),
        }
    )

    masked_df = _apply_sensor_dropout(df, config, train_ids)
    token = (
        f"dropout{config.sensor_dropout}-{config.sensor_dropout_length}-{config.seed}"
    )
    features = build_features_cached(
        masked_df,
        feature_config,
        cache_token=token if config.sensor_dropout > 0 else "",
    )

    _X_train, y_train, _, _ = make_transitions(
        features,
        masked_df,
        sequence_ids=train_ids,
        min_position=config.min_position,
        stride=config.stride,
    )
    X_val, y_val, is_final, _ = make_transitions(
        features, masked_df, sequence_ids=val_ids, min_position=0
    )

    # Early-stopping eval set drawn from training sequences only.
    rng = np.random.default_rng(config.seed + 1)
    n_eval = max(1, int(config.eval_fraction * len(train_ids)))
    eval_ids = list(rng.choice(train_ids, size=n_eval, replace=False))
    fit_ids = [s for s in train_ids if s not in set(eval_ids)]
    X_fit, y_fit, _, _ = make_transitions(
        features,
        masked_df,
        sequence_ids=fit_ids,
        min_position=config.min_position,
        stride=config.stride,
    )
    X_eval, y_eval, _, _ = make_transitions(
        features,
        masked_df,
        sequence_ids=eval_ids,
        min_position=config.min_position,
        stride=config.stride,
    )

    model = make_model(config).fit(X_fit, y_fit, X_eval, y_eval)
    val_proba = model.predict_proba(X_val)
    report = log_loss_report(y_val, val_proba, classes, is_final)

    baselines = {
        "constant_marginal": constant_baseline(y_train, y_val, classes),
    }

    result = ExperimentResult(
        config=config,
        metrics=report,
        classes=classes,
        model=model,
        val_predictions=val_proba,
        val_y=y_val,
        val_is_final=is_final,
        baselines=baselines,
    )
    if hasattr(model, "feature_importance"):
        result.feature_importance = model.feature_importance()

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

    run = _wandb_init(config)
    if run is not None:
        scalars = {
            key: value
            for key, value in report.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }
        scalars |= {f"baseline/{k}": v for k, v in baselines.items()}
        if result.rollout is not None:
            scalars |= {f"rollout/{k}": v for k, v in result.rollout["metrics"].items()}
            run.log(
                {
                    "rollout/per_horizon_ll": result.rollout["per_horizon_ll"],
                }
            )
        run.log(scalars)
        if result.feature_importance is not None:
            import wandb

            top = result.feature_importance.head(25)
            run.log(
                {
                    "feature_importance": wandb.Table(
                        dataframe=top.rename_axis("feature").reset_index()
                    )
                }
            )
        run.finish()

    logger.info(
        "[%s] log_loss=%.4f final=%.4f (constant %.4f)%s",
        config.name,
        report["log_loss"],
        report.get("log_loss_final", float("nan")),
        baselines["constant_marginal"],
        (
            f" [{getattr(model, 'task_type_resolved_', config.model_name)}]"
            if hasattr(model, "task_type_resolved_")
            else ""
        ),
    )
    return result


def results_table(results: list[ExperimentResult]) -> pd.DataFrame:
    """Compact comparison table across experiments (for notebooks/reports)."""
    rows = []
    for result in results:
        row = {
            "name": result.config.name,
            "groups": "+".join(result.config.features.feature_groups),
            "log_loss": result.metrics["log_loss"],
            "log_loss_final": result.metrics.get("log_loss_final", np.nan),
            "baseline": result.baselines.get("constant_marginal", np.nan),
        }
        if result.rollout is not None:
            row |= {f"roll/{k}": v for k, v in result.rollout["metrics"].items()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")
