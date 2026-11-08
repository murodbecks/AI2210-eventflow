"""Tests for the transition framing and validation metrics."""

import numpy as np
import pandas as pd
import pytest

from eventflow.framing import make_transitions, next_event_type, prediction_rows
from eventflow.validation import (
    constant_baseline,
    log_loss_report,
    multiclass_log_loss,
    split_sequences,
)


def test_next_event_type_aligned(synth_factory):
    df = synth_factory(seed=10, n_sequences=2, length=5)
    nxt = next_event_type(df)
    sorted_by_pos = df.sort_values(["sequence_id", "event_index"])
    expected = {}
    for sid, group in sorted_by_pos.groupby("sequence_id"):
        events = group["event_type"].tolist()
        for i, (_, row) in enumerate(group.iterrows()):
            expected[row.name] = events[i + 1] if i + 1 < len(events) else np.nan
    for idx, value in nxt.items():
        if pd.isna(expected[idx]):
            assert pd.isna(value)
        else:
            assert value == expected[idx]


def test_make_transitions_targets_and_flags(synth_factory):
    df = synth_factory(seed=11, n_sequences=2, length=6)
    features = df.copy()  # features content irrelevant here
    _X, y, is_final, sequences = make_transitions(features, df, min_position=1, stride=2)
    # positions 1..4 have targets; final transition is position 4 (len-2)
    assert y.notna().all()
    assert is_final.sum() == 2
    for sid in sequences.unique():
        in_seq = (sequences == sid).reindex(df.index, fill_value=False)
        finals = df.loc[
            in_seq & is_final.reindex(df.index, fill_value=False), "event_index"
        ]
        assert finals.tolist() == [4]
        assert df.loc[in_seq, "event_index"].min() >= 1
    # targets are the *next* event, verified positionally
    for idx in y.index:
        row = df.loc[idx]
        nxt = df[
            (df["sequence_id"] == row["sequence_id"])
            & (df["event_index"] == row["event_index"] + 1)
        ]["event_type"].iloc[0]
        assert y.loc[idx] == nxt


def test_stride_keeps_final_transitions(synth_factory):
    df = synth_factory(seed=12, n_sequences=2, length=8)
    _X, _y, is_final, _ = make_transitions(df, df, min_position=0, stride=100)
    # Extreme stride keeps position 0 (stride-aligned) plus every sequence's
    # final transition (position len-2 = 6) — finals are never dropped.
    assert is_final.sum() == 2
    kept_positions = df.loc[_X.index, "event_index"].tolist()
    assert sorted(kept_positions) == [0, 0, 6, 6]


def test_prediction_rows_are_last_events(synth_factory):
    df = synth_factory(seed=13, n_sequences=3, length=5)
    rows = prediction_rows(df, df)
    assert len(rows) == 3
    for idx in rows.index:
        assert df.loc[idx, "event_index"] == 4


def test_log_loss_report_and_per_class():
    classes = ["A", "B", "C"]
    y = pd.Series(["A", "B", "B", "C"])
    proba = pd.DataFrame(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.4, 0.3], [0.05, 0.05, 0.9]],
        columns=classes,
    )
    is_final = pd.Series([False, False, False, True])
    report = log_loss_report(y, proba, classes, is_final)
    assert report["log_loss"] == pytest.approx(multiclass_log_loss(y, proba, classes))
    assert report["log_loss_final"] == pytest.approx(-np.log(0.9))
    assert report["per_class_cost"]["C"] == pytest.approx(-np.log(0.9))


def test_multiclass_log_loss_zero_probabilities_clipped():
    y = pd.Series(["B"])
    proba = pd.DataFrame([[1.0, 0.0]], columns=["A", "B"])
    assert np.isfinite(multiclass_log_loss(y, proba, ["A", "B"]))


def test_constant_baseline_matches_cross_entropy():
    y_train = pd.Series(["A"] * 3 + ["B"])
    y_val = pd.Series(["A", "B"])
    classes = ["A", "B"]
    score = constant_baseline(y_train, y_val, classes)
    # Cross-entropy of the train marginal (0.75/0.25) on a 50/50 val set.
    expected = (-np.log(0.75) + -np.log(0.25)) / 2
    assert score == pytest.approx(expected)


def test_split_sequences_are_disjoint_and_seed_stable():
    ids = pd.Series([f"S{i % 10}" for i in range(40)])
    train, val = split_sequences(ids, n_val=3, seed=0)
    assert len(val) == 3
    assert set(train) & set(val) == set()
    assert set(train) | set(val) == set(pd.unique(ids))
    again_train, again_val = split_sequences(ids, n_val=3, seed=0)
    assert again_val == val
    assert again_train == train
