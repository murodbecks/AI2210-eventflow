"""Causality guards and structural checks for the feature pipeline.

The future-mutation tests are the project's leakage insurance: features at
position t must be identical no matter what happens after t (or in other
sequences), for every feature group.
"""

import numpy as np
import pandas as pd
import pytest

from eventflow.config import FeatureConfig
from eventflow.features import FEATURE_GROUPS, build_features

ALL_GROUPS = tuple(FEATURE_GROUPS)


def test_future_mutation_never_changes_earlier_features(synth_factory):
    df = synth_factory(seed=1, n_sequences=3, length=12)
    config = FeatureConfig(
        feature_groups=ALL_GROUPS, event_classes=("A", "B", "C"), use_cache=False
    )
    baseline = build_features(df, config)

    mutated = df.copy()
    # Destroy everything strictly after position 5 in every sequence, across
    # all value columns. event_type stays inside the pinned vocabulary (a
    # fixed class list is what real experiments and rollouts always use).
    rng = np.random.default_rng(99)
    mask = mutated["event_index"] > 5
    for column in mutated.columns:
        if column in ("sequence_id", "event_index"):
            continue
        if column == "event_type":
            choices = rng.choice(["A", "B", "C"], mask.sum())
            mutated.loc[mask, column] = choices
        elif pd.api.types.is_string_dtype(mutated[column]):
            mutated.loc[mask, column] = "ZZZ_FUTURE"
        elif pd.api.types.is_integer_dtype(mutated[column]):
            mutated.loc[mask, column] = rng.integers(-50, 50, mask.sum())
        else:
            mutated.loc[mask, column] = rng.uniform(-50, 50, mask.sum())

    after = build_features(mutated, config)
    keep = df["event_index"] <= 5
    pd.testing.assert_frame_equal(
        baseline.loc[keep], after.loc[keep], check_dtype=False
    )


def test_other_sequences_do_not_leak(synth_factory):
    df = synth_factory(seed=2, n_sequences=3, length=10)
    config = FeatureConfig(feature_groups=ALL_GROUPS, use_cache=False)
    baseline = build_features(df, config)

    mutated = df.copy()
    only_s1 = mutated["sequence_id"] == "S1"
    mutated.loc[only_s1, "event_type"] = "C"
    mutated.loc[only_s1, "timestamp"] = mutated.loc[only_s1, "timestamp"] * 7 + 100

    after = build_features(mutated, config)
    not_s1 = df["sequence_id"] != "S1"
    pd.testing.assert_frame_equal(
        baseline.loc[not_s1], after.loc[not_s1], check_dtype=False
    )


def test_sensor_mutation_leaves_reduced_features_untouched(synth_factory):
    """The event/time-only config must be invariant to measurements."""
    from eventflow.features import SENSOR_COLUMNS

    df = synth_factory(seed=3, n_sequences=2, length=10)
    reduced = FeatureConfig(
        feature_groups=(
            "last_events",
            "streaks",
            "window_shares",
            "time_since_last",
            "gaps",
            "expanding",
        ),
        use_cache=False,
    )
    baseline = build_features(df, reduced)

    mutated = df.copy()
    mutated[list(SENSOR_COLUMNS)] = np.random.default_rng(7).uniform(
        -999, 999, (len(mutated), len(SENSOR_COLUMNS))
    )
    after = build_features(mutated, reduced)
    pd.testing.assert_frame_equal(baseline, after, check_dtype=False)


def test_synthetic_sensor_rows_degrade_gracefully(synth_factory):
    """Hollow rows keep non-sensor features alive; sensor stats use n_real."""
    from eventflow.features import SENSOR_COLUMNS

    df = synth_factory(seed=4, n_sequences=1, length=8)
    config = FeatureConfig(
        feature_groups=ALL_GROUPS,
        window_sizes=(4,),
        event_classes=("A", "B", "C"),
        use_cache=False,
    )
    hollow = df.copy()
    tail = hollow["event_index"] >= 6
    hollow.loc[tail, list(SENSOR_COLUMNS)] = np.nan
    after = build_features(hollow, config)

    # Window counts track how much of the window is real.
    assert after.loc[df["event_index"] == 6, "n_real_w4"].iloc[0] == 3.0
    assert after.loc[df["event_index"] == 7, "n_real_w4"].iloc[0] == 2.0
    assert np.isnan(after.loc[df["event_index"] == 6, "load_reading"]).iloc[0]
    # Event-identity features still computed on synthetic rows.
    assert not after.loc[tail, "event_streak_len"].isna().any()


def test_window_share_values_hand_computed():
    df = pd.DataFrame(
        {
            "sequence_id": ["S"] * 5,
            "event_index": range(5),
            "timestamp": [1.0, 2.0, 3.0, 4.0, 5.0],
            "event_type": ["A", "A", "B", "A", "A"],
        }
    )
    config = FeatureConfig(
        feature_groups=("window_shares",),
        window_sizes=(3,),
        event_classes=("A", "B"),
        use_cache=False,
    )
    features = build_features(df, config)
    # Position 3 (0-based) window = last 3 events {A, B, A} -> share_A = 2/3
    assert features.loc[3, "share_A_w3"] == pytest.approx(2 / 3)
    assert features.loc[3, "share_B_w3"] == pytest.approx(1 / 3)
    # Early positions shrink the window: only 2 events seen.
    assert features.loc[1, "share_A_w3"] == pytest.approx(1.0)


def test_streak_and_time_since_last_values():
    df = pd.DataFrame(
        {
            "sequence_id": ["S", "S", "S", "S"],
            "event_index": range(4),
            "timestamp": [1.0, 2.0, 4.0, 9.0],
            "event_type": ["A", "A", "B", "A"],
        }
    )
    config = FeatureConfig(
        feature_groups=("streaks", "time_since_last"),
        event_classes=("A", "B"),
        use_cache=False,
    )
    features = build_features(df, config)
    assert features["event_streak_len"].tolist() == [1, 2, 1, 1]
    # Strictly-previous occurrence: at position 3 (A), the previous A was at t=2.
    assert features.loc[3, "time_since_A"] == pytest.approx(9 - 2)
    assert features.loc[3, "time_since_B"] == pytest.approx(9 - 4)
    assert features.loc[0, "time_since_A"] != features.loc[0, "time_since_A"]  # NaN
    assert features.loc[1, "time_since_A"] == pytest.approx(2 - 1)


def test_fixed_event_classes_pin_columns(synth_factory):
    """Rollout frames must produce identical columns to training frames."""
    df = synth_factory(seed=5, n_sequences=2, length=6)
    config = FeatureConfig(
        feature_groups=("window_shares", "time_since_last"),
        event_classes=("A", "B", "C"),
        use_cache=False,
    )
    features = build_features(df, config)
    expected = [f"share_{c}_w{w}" for w in (10, 20, 50) for c in "ABC"] + [
        f"time_since_{c}" for c in "ABC"
    ]
    assert sorted(features.columns) == sorted(expected)


def test_unknown_group_rejected(synth_factory):
    df = synth_factory(seed=6, n_sequences=1, length=4)
    config = FeatureConfig(feature_groups=("nonexistent",), use_cache=False)
    with pytest.raises(ValueError, match="Unknown feature groups"):
        build_features(df, config)


def test_window_share_after_window_is_a_true_share():
    """Regression test: shares must stay in [0, 1] once position > window."""
    df = pd.DataFrame(
        {
            "sequence_id": ["S"] * 5,
            "event_index": range(5),
            "timestamp": [1.0, 2.0, 3.0, 4.0, 5.0],
            "event_type": ["A", "A", "B", "A", "A"],
        }
    )
    config = FeatureConfig(
        feature_groups=("window_shares",),
        window_sizes=(3,),
        event_classes=("A", "B"),
        use_cache=False,
    )
    features = build_features(df, config)
    # Position 4 window = last 3 events {B, A, A} -> share_A = 2/3 (not 1.0).
    assert features.loc[4, "share_A_w3"] == pytest.approx(2 / 3)
    assert features.loc[4, "share_B_w3"] == pytest.approx(1 / 3)
    assert (features.to_numpy() <= 1.0 + 1e-9).all()


def test_rows_since_last_values():
    df = pd.DataFrame(
        {
            "sequence_id": ["S", "S", "S", "S", "T", "T"],
            "event_index": [0, 1, 2, 3, 0, 1],
            "timestamp": [1.0, 2.0, 4.0, 9.0, 1.0, 2.0],
            "event_type": ["A", "A", "B", "A", "B", "A"],
        }
    )
    config = FeatureConfig(
        feature_groups=("rows_since_last",),
        event_classes=("A", "B"),
        use_cache=False,
    )
    f = build_features(df, config)
    # Sequence S: A A B A -> rows since A = 0,0,1,0 ; since B = nan,nan,0,1
    assert f.loc[:3, "rows_since_A"].tolist() == [0, 0, 1, 0]
    assert f.loc[:3, "rows_since_B"].isna().tolist()[:2] == [True, True]
    assert f.loc[2:3, "rows_since_B"].tolist() == [0, 1]
    # Sequence T must not inherit anything from S: A has not occurred at its row 0.
    assert np.isnan(f.loc[4, "rows_since_A"])
    assert f.loc[5, "rows_since_B"] == 1
