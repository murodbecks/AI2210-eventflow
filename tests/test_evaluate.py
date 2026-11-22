"""Tests for eventflow.evaluate: metrics, splits, test-set prediction."""

import numpy as np
import pandas as pd
import pytest

from eventflow.evaluate import (
    log_loss_report,
    multiclass_log_loss,
    predict_next_proba,
    score_test,
    split_sequences,
)
from eventflow.modeling import MarginalModel


def _chain_df(n_sequences: int = 3, length: int = 12) -> pd.DataFrame:
    cycle = ["A", "B", "C"]
    return pd.DataFrame(
        {
            "sequence_id": [f"S{s}" for s in range(n_sequences) for _ in range(length)],
            "event_index": list(range(length)) * n_sequences,
            "timestamp": [0.5 * t for t in range(length)] * n_sequences,
            "event_type": [
                cycle[(t + s) % 3] for s in range(n_sequences) for t in range(length)
            ],
        }
    )


class TestSplitsAndMetrics:
    def test_split_sequences_disjoint_cover(self, event_df):
        train, val = split_sequences(event_df["sequence_id"], 1, seed=0)
        assert set(train) | set(val) == set(event_df["sequence_id"])
        assert not set(train) & set(val)

    def test_multiclass_log_loss_penalty(self):
        y = pd.Series(["A", "B"])
        confident_wrong = pd.DataFrame([[0.99, 0.01], [0.99, 0.01]], columns=["A", "B"])
        assert multiclass_log_loss(y, confident_wrong, ["A", "B"]) > np.log(2)

    def test_log_loss_report_views(self):
        df = _chain_df(n_sequences=2)
        y = df.groupby("sequence_id")["event_type"].shift(-1)
        proba = MarginalModel().fit(df).predict_proba(df)
        report = log_loss_report(
            y,
            proba,
            ["A", "B", "C"],
            sequence_ids=df["sequence_id"],
            positions=df["event_index"],
            test_min_position=4,
        )
        # main view: rows with position >= 4 (7 per sequence)
        assert report["n"] == 2 * 7
        # last view: one final transition per sequence
        assert report["n_last"] == 2
        # all view: every scored transition
        assert report["n_all"] == 2 * 11
        assert set(report["per_class_cost"]) == {"A", "B", "C"}
        # Constant marginal prediction: log loss equals the scored rows'
        # empirical entropy under the (constant) predicted distribution.
        p = proba.to_numpy()[0]
        freq = y.dropna().value_counts(normalize=True).reindex(proba.columns)
        expected = -(freq.to_numpy() * np.log(p)).sum()
        assert report["log_loss_all"] == pytest.approx(expected, abs=1e-9)


class TestTestSetPrediction:
    def test_predict_next_proba_one_row_per_sequence(self):
        df = _chain_df(n_sequences=3)
        model = MarginalModel().fit(df)
        proba = predict_next_proba(model, df)
        assert proba.shape == (3, 3)
        assert list(proba.index) == ["S0", "S1", "S2"]
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_next_proba_survives_shuffled_rows(self):
        df = _chain_df(n_sequences=2).sample(frac=1.0, random_state=0)
        model = MarginalModel().fit(df)
        proba = predict_next_proba(model, df)
        assert sorted(proba.index) == ["S0", "S1"]

    def test_score_test_reads_labels(self, tmp_path):
        proba = pd.DataFrame(
            [[0.7, 0.3], [0.2, 0.8]], index=["T1", "T2"], columns=["A", "B"]
        )
        labels = tmp_path / "labels.csv"
        labels.write_text("sequence_id,next_event\nT1,A\nT2,A\n")
        expected = -(np.log(0.7) + np.log(0.2)) / 2
        assert score_test(proba, labels) == pytest.approx(expected)
