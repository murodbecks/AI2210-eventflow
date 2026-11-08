"""Final model: refit on every training sequence, predict test prefixes, evaluate.

Protocol (no validation fold is held out — model selection already happened
on the seeded validation runs):

1. **Stage A** — fit on 95% of training sequences with early stopping on the
   other 5%. This picks the number of trees and fits the calibration
   temperature on rows the model never trained on.
2. **Stage B** — refit on *all* training sequences with that many trees and
   no eval set. The stage-A temperature is reused.
3. **Predict** — build the same causal features on the test prefixes and score
   the last observed row of each sequence (the row right before the event to
   predict).
4. **Evaluate** (optional, explicit) — compare with the test labels. The
   labels are read only here and never feed training or any choice above.
"""

from dataclasses import dataclass

import pandas as pd

from eventflow.calibration import apply_temperature
from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import (
    build_experiment_features,
    fit_with_early_stopping,
    resolve_feature_config,
)
from eventflow.features import build_features_cached
from eventflow.framing import make_transitions, next_event_type, prediction_rows
from eventflow.models.catboost_model import CatBoostNextEvent
from eventflow.validation import (
    multiclass_log_loss,
    per_class_costs,
    previous_event_baseline,
)

LABEL_COLUMN = "next_event"


@dataclass
class FinalModel:
    """A model refit on all training sequences plus what is needed to serve it."""

    model: CatBoostNextEvent
    temperature: float
    classes: list[str]
    feature_config: FeatureConfig
    n_trees: int
    config: ExperimentConfig

    def metadata(self) -> dict:
        return {
            "experiment": self.config.name,
            "seed": self.config.seed,
            "temperature": self.temperature,
            "n_trees": self.n_trees,
            "feature_config": self.feature_config.cache_key_fields(),
            "min_position": self.config.min_position,
            "stride": self.config.stride,
        }


def train_final_model(config: ExperimentConfig, train_df: pd.DataFrame) -> FinalModel:
    """Stage A (early stopping + temperature) then stage B (refit on all)."""
    classes = sorted(train_df["event_type"].unique().tolist())
    feature_config = resolve_feature_config(config, classes)
    all_ids = list(pd.unique(train_df["sequence_id"]))
    masked_df, features = build_experiment_features(
        train_df, config, feature_config, all_ids
    )

    stage_a, temperature = fit_with_early_stopping(
        config, features, masked_df, all_ids, classes
    )
    n_trees = int(stage_a.best_iteration_) + 1

    X_all, y_all, _, _ = make_transitions(
        features,
        masked_df,
        min_position=config.min_position,
        stride=config.stride,
    )
    params = {k: v for k, v in config.model.items() if k != "early_stopping_rounds"}
    params["iterations"] = n_trees
    # No eval set here, so the wrapper drops early_stopping_rounds itself.
    model = CatBoostNextEvent(random_seed=config.seed, **params).fit(X_all, y_all)
    return FinalModel(
        model=model,
        temperature=temperature,
        classes=classes,
        feature_config=feature_config,
        n_trees=n_trees,
        config=config,
    )


def predict_sequences(
    model, feature_config: FeatureConfig, df: pd.DataFrame, temperature: float = 1.0
) -> pd.DataFrame:
    """Next-event probabilities for each sequence's last observed event.

    Returns one row per ``sequence_id`` (the index), columns = model classes.
    """
    features = build_features_cached(df, feature_config)
    rows = prediction_rows(features, df)
    proba = model.predict_proba(rows)
    if temperature != 1.0:
        proba = apply_temperature(proba, temperature)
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
