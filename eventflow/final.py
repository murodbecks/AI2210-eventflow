"""Final model: refit on every training sequence, predict test prefixes, evaluate.

Protocol (no validation fold is held out — model selection already happened
on the seeded validation runs):

1. **Stage A** — fit on 95% of training sequences with early stopping on the
   other 5%. This picks the number of iterations (CatBoost trees, RNN
   epochs).
2. **Stage B** — refit on *all* training sequences for that many iterations
   and no eval set (``NextEventModel.refit_params``).
3. **Predict** — build the same causal features on the test prefixes and score
   the last observed row of each sequence (the row right before the event to
   predict).
4. **Evaluate** (optional, explicit) — compare with the test labels. The
   labels are read only here and never feed training or any choice above.
"""

from dataclasses import dataclass

import pandas as pd

from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import (
    build_experiment_features,
    fit_with_early_stopping,
    make_model,
    model_history,
    resolve_feature_config,
)
from eventflow.features import build_features_cached
from eventflow.framing import make_transitions, next_event_type, prediction_rows
from eventflow.models.base import NextEventModel
from eventflow.validation import (
    multiclass_log_loss,
    per_class_costs,
    previous_event_baseline,
)

LABEL_COLUMN = "next_event"


@dataclass
class FinalModel:
    """A model refit on all training sequences plus what is needed to serve it."""

    model: NextEventModel
    classes: list[str]
    feature_config: FeatureConfig
    n_iterations: int  # CatBoost trees / RNN epochs of the refit
    config: ExperimentConfig

    def metadata(self) -> dict:
        return {
            "experiment": self.config.name,
            "model_name": self.config.model_name,
            "seed": self.config.seed,
            "n_iterations": self.n_iterations,
            "feature_config": self.feature_config.cache_key_fields(),
            "min_position": self.config.min_position,
            "stride": self.config.stride,
        }


def train_final_model(config: ExperimentConfig, train_df: pd.DataFrame) -> FinalModel:
    """Stage A (early stopping) then stage B (refit on all)."""
    classes = sorted(train_df["event_type"].unique().tolist())
    feature_config = resolve_feature_config(config, classes)
    all_ids = list(pd.unique(train_df["sequence_id"]))
    masked_df, features = build_experiment_features(
        train_df, config, feature_config, all_ids
    )

    stage_a = fit_with_early_stopping(config, features, masked_df, all_ids)
    best = int(stage_a.best_iteration_)

    X_all, y_all, _, _ = make_transitions(
        features,
        masked_df,
        min_position=config.min_position,
        stride=config.stride,
    )
    model = make_model(config, type(stage_a).refit_params(config.model, best))
    model.fit(X_all, y_all, history=model_history(model, masked_df, features))
    return FinalModel(
        model=model,
        classes=classes,
        feature_config=feature_config,
        n_iterations=best + 1,
        config=config,
    )


def predict_sequences(
    model, feature_config: FeatureConfig, df: pd.DataFrame
) -> pd.DataFrame:
    """Next-event probabilities for each sequence's last observed event.

    Returns one row per ``sequence_id`` (the index), columns = model classes.
    """
    features = build_features_cached(df, feature_config)
    rows = prediction_rows(features, df)
    proba = model.predict_proba(rows, history=model_history(model, df, features))
    proba.index = pd.Index(
        df.loc[rows.index, "sequence_id"].to_numpy(), name="sequence_id"
    )
    return proba.sort_index()


def evaluate_predictions(
    proba: pd.DataFrame, labels: pd.DataFrame, classes: list[str]
) -> dict:
    """Log Loss of per-sequence predictions against ``labels``.

    ``labels`` has columns ``sequence_id`` and ``next_event``. Every labelled
    sequence must have a prediction.
    """
    y = labels.set_index("sequence_id")[LABEL_COLUMN]
    missing = set(y.index) - set(proba.index)
    if missing:
        raise ValueError(f"No prediction for {len(missing)} labelled sequences")
    aligned = proba.loc[y.index]
    return {
        "log_loss": multiclass_log_loss(y, aligned, classes),
        "n": len(y),
        "per_class_cost": per_class_costs(y, aligned, classes).to_dict(),
    }


def previous_event_reference(
    train_df: pd.DataFrame, test_df: pd.DataFrame, labels: pd.DataFrame
) -> float:
    """The spec's previous-event transition-table baseline, scored on test."""
    classes = sorted(train_df["event_type"].unique().tolist())
    nxt = next_event_type(train_df)
    has_next = nxt.notna()
    train_pairs = pd.DataFrame(
        {
            "previous": train_df.loc[has_next, "event_type"].to_numpy(),
            "next": nxt[has_next].to_numpy(),
        }
    )
    last = test_df.loc[
        test_df.groupby("sequence_id")["event_index"].idxmax(),
        ["sequence_id", "event_type"],
    ].set_index("sequence_id")["event_type"]
    y = labels.set_index("sequence_id")[LABEL_COLUMN]
    return previous_event_baseline(y, last.loc[y.index], train_pairs, classes)
