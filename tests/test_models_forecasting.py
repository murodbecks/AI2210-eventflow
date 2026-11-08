"""Fast tests for the CatBoost wrapper and the recursive rollout engine."""

import numpy as np
import pandas as pd
import pytest

from eventflow.config import FeatureConfig
from eventflow.features import SENSOR_COLUMNS
from eventflow.forecasting import (
    EventSynthesizer,
    RecursiveForecaster,
    rollout_metrics,
)
from eventflow.framing import make_transitions
from eventflow.models.catboost_model import CatBoostNextEvent


class FixedModel:
    """Stub model: fixed class probabilities, ignores features."""

    classes_ = ("A", "B", "C")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        p = np.tile([0.6, 0.3, 0.1], (len(X), 1))
        return pd.DataFrame(p, columns=self.classes_, index=X.index)


def test_catboost_wrapper_probabilities(synth_factory):
    df = synth_factory(seed=20, n_sequences=3, length=14)
    config = FeatureConfig(
        feature_groups=("last_events", "window_shares", "gaps", "sensors"),
        window_sizes=(5,),
        event_classes=("A", "B", "C"),
        use_cache=False,
    )
    from eventflow.features import build_features

    features = build_features(df, config)
    X, y, _, _ = make_transitions(features, df, min_position=1)
    model = CatBoostNextEvent(iterations=10, depth=3, verbose=False)
    model.fit(X, y)

    proba = model.predict_proba(X.head(5))
    assert list(proba.columns) == model.classes_
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all().all()

    importance = model.feature_importance()
    assert set(importance.index) == set(X.columns)
    assert len(importance) == len(X.columns)
    assert importance.sum() == pytest.approx(100.0, abs=1e-6)


def test_catboost_handles_nan_categoricals(synth_factory):
    df = synth_factory(seed=21, n_sequences=2, length=10)
    config = FeatureConfig(
        feature_groups=("last_events",), event_classes=("A", "B", "C"), use_cache=False
    )
    from eventflow.features import build_features

    features = build_features(df, config)
    X, y, _, _ = make_transitions(features, df, min_position=0)
    model = CatBoostNextEvent(iterations=5, verbose=False)
    model.fit(X, y)  # first-row lags are NaN categoricals -> "__MISSING__"
    assert np.isfinite(model.predict_proba(X).to_numpy()).all()


def test_synthesizer_deterministic_subsystem_and_fields(synth_factory):
    df = synth_factory(seed=22, n_sequences=2, length=12)
    synth = EventSynthesizer.from_train_df(df, seed=0)
    rng = np.random.default_rng(0)
    prev = df.iloc[5]
    row = synth.synthesize_row(prev, "A", rng)
    assert row["event_index"] == prev["event_index"] + 1
    assert row["timestamp"] > prev["timestamp"]
    assert row["subsystem"] == synth.subsystem_map["A"]
    assert row["device_family"] == prev["device_family"]
    assert all(np.isnan(row[c]) for c in SENSOR_COLUMNS)
    assert row["is_synthetic"] is True


def test_recursive_rollout_smoke(synth_factory):
    df = synth_factory(seed=23, n_sequences=2, length=12)
    config = FeatureConfig(
        feature_groups=("last_events", "streaks", "window_shares", "gaps"),
        window_sizes=(4,),
        event_classes=("A", "B", "C"),
        use_cache=False,
    )
    from eventflow.features import build_features

    # Build features once on prefixes to sanity-check column layout.
    prefix = df[df["event_index"] <= 8]
    assert build_features(prefix, config).shape[0] == len(prefix)

    synth = EventSynthesizer.from_train_df(df, seed=0)
    forecaster = RecursiveForecaster(FixedModel(), config, synth)

    actual = df[df["event_index"] > 8][
        ["sequence_id", "event_index", "timestamp", "event_type"]
    ].reset_index(drop=True)
    result = forecaster.rollout(
        prefix, horizon=3, n_samples=2, temperature=1.0, actual=actual, seed=0
    )

    paths = result["paths"]
    assert len(paths) == 2 * 2 * 3  # sequences x samples x horizon
    assert (
        paths.groupby("sequence_id")["event_index"]
        .apply(lambda s: s.is_monotonic_increasing)
        .all()
    )
    assert (
        paths.groupby("sequence_id")["timestamp"]
        .apply(lambda s: s.is_monotonic_increasing)
        .all()
    )
    assert paths["event_type"].isin(["A", "B", "C"]).all()
    # Per-horizon LL is finite and matches the fixed distribution's truth cost.
    ll = result["per_horizon_ll"]
    assert len(ll) == 3 and all(np.isfinite(v) for v in ll)
    costs = {"A": -np.log(0.6), "B": -np.log(0.3), "C": -np.log(0.1)}
    for step in range(3):
        truth = actual[actual["event_index"] == 9 + step]["event_type"]
        expected = np.mean([costs[t] for t in truth] + [costs[t] for t in truth])
        assert ll[step] == pytest.approx(expected, abs=1e-9)


def test_rollout_metrics_sanity():
    generated = pd.DataFrame(
        {
            "sequence_id": ["S::s0"] * 3 + ["S::s1"] * 3,
            "base_sequence": ["S"] * 6,
            "horizon": [1, 2, 3] * 2,
            "event_type": ["A", "B", "A", "A", "B", "C"],
        }
    )
    actual = pd.DataFrame(
        {
            "sequence_id": ["S"] * 3,
            "event_index": [1, 2, 3],
            "event_type": ["A", "B", "C"],
        }
    )
    metrics = rollout_metrics(generated, actual)
    assert 0.0 <= metrics["js_marginal"] <= 1.0
    assert 0.0 <= metrics["js_bigram"] <= 1.0
    assert 0.0 <= metrics["unique_path_ratio"] <= 1.0
    assert metrics["unique_path_ratio"] == pytest.approx(1.0)  # two distinct paths
