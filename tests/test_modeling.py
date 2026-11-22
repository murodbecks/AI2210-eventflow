"""Tests for eventflow.modeling: target, baselines, CatBoost, causality guard."""

from typing import ClassVar

import numpy as np
import pandas as pd

from eventflow.modeling import (
    CatBoostNextEvent,
    MarginalModel,
    PreviousEventModel,
    XGBoostNextEvent,
    next_event_type,
)

FAST_PARAMS = {"iterations": 15, "learning_rate": 0.3}


def _chain_df(n_sequences: int = 3, length: int = 12) -> pd.DataFrame:
    """Deterministic A -> B -> C -> A ... chains (shuffled row order)."""
    cycle = ["A", "B", "C"]
    rows = [
        {
            "sequence_id": f"S{s}",
            "event_index": t,
            "timestamp": 0.5 * t,
            "event_type": cycle[(t + s) % 3],
            "subsystem": "Power",
            "severity": 1,
            "shift_code": 0,
            "operator_group": "G1",
            "device_family": "F1",
            "firmware_channel": "FW1",
        }
        for s in range(n_sequences)
        for t in range(length)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)


class TestNextEventType:
    def test_matches_shift_within_sequence(self, event_df):
        result = next_event_type(event_df)
        expected = (
            event_df.sort_values(["sequence_id", "event_index"])
            .groupby("sequence_id")["event_type"]
            .shift(-1)
            .reindex(event_df.index)
        )
        same = (result == expected) | (result.isna() & expected.isna())
        assert same.all()

    def test_last_row_of_each_sequence_is_nan(self, event_df):
        result = next_event_type(event_df)
        last = event_df["event_index"] == event_df.groupby("sequence_id")[
            "event_index"
        ].transform("max")
        assert result[last].isna().all()
        assert result[~last].notna().all()


class TestMarginalModel:
    def test_predicts_training_frequencies(self, event_df):
        model = MarginalModel().fit(event_df)
        proba = model.predict_proba(event_df)
        assert list(proba.columns) == model.classes_
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert proba["A"].nunique() == 1  # constant prediction


class TestPreviousEventModel:
    def test_learns_deterministic_chain(self):
        df = _chain_df(length=30)
        model = PreviousEventModel().fit(df)
        proba = model.predict_proba(df)
        # After A the chain always continues with B (Laplace-smoothed:
        # (n + 1) / (n + 3) with n = 30 A->B transitions per sequence).
        after_a = proba[df["event_type"] == "A"]
        assert (after_a["B"] > 0.9).all()

    def test_falls_back_to_marginal_on_unseen_event(self):
        df = _chain_df()
        model = PreviousEventModel().fit(df)
        unseen = df.copy()
        unseen["event_type"] = "NEVER_SEEN"
        proba = model.predict_proba(unseen)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert proba["A"].nunique() == 1


class TestCatBoostNextEvent:
    def test_predict_proba_contract(self, event_df):
        model = CatBoostNextEvent(min_position=0, **FAST_PARAMS).fit(event_df)
        proba = model.predict_proba(event_df)
        assert isinstance(proba, pd.DataFrame)
        assert list(proba.columns) == model.classes_
        assert proba.index.equals(event_df.index)
        assert (proba.to_numpy() >= 0).all()
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_learns_deterministic_chain(self):
        df = _chain_df()
        model = CatBoostNextEvent(n_lags=2, min_position=0, **FAST_PARAMS).fit(df)
        proba = model.predict_proba(df)
        after_a = proba[df["event_type"] == "A"]
        assert after_a["B"].mean() > 0.5

    def test_causality_future_and_other_sequences(self, event_df):
        """Row t's prediction must not change when the future or neighbours do."""
        model = CatBoostNextEvent(min_position=0, **FAST_PARAMS).fit(event_df)
        proba_before = model.predict_proba(event_df)

        # Append four genuine future rows to S0 (event_index past its end).
        s0 = event_df[event_df["sequence_id"] == "S0"]
        future = s0.tail(4).copy()
        future["event_index"] = s0["event_index"].max() + 1 + np.arange(4)
        future["event_type"] = "Z"
        mutated = pd.concat([event_df, future], ignore_index=True)
        mutated.loc[mutated["sequence_id"] == "S1", "event_type"] = "Z"

        proba_after = model.predict_proba(mutated)
        # S1's own rows legitimately changed; S0 (future appended) and the
        # untouched S2 must be identical.
        stable = event_df["sequence_id"].isin(["S0", "S2"]).to_numpy()
        assert np.allclose(
            proba_before[stable].to_numpy(),
            proba_after.iloc[: len(event_df)][stable].to_numpy(),
        )


class TestXGBoostNextEvent:
    # CPU + tiny trees: the local suite must not need a GPU.
    FAST: ClassVar[dict] = {
        "n_estimators": 15,
        "learning_rate": 0.3,
        "device": "cpu",
        "max_depth": 4,
    }

    def test_predict_proba_contract(self, event_df):
        model = XGBoostNextEvent(min_position=0, **self.FAST).fit(event_df)
        proba = model.predict_proba(event_df)
        assert list(proba.columns) == model.classes_
        assert proba.index.equals(event_df.index)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_learns_deterministic_chain(self):
        df = _chain_df()
        model = XGBoostNextEvent(n_lags=2, min_position=0, **self.FAST).fit(df)
        proba = model.predict_proba(df)
        after_a = proba[df["event_type"] == "A"]
        assert after_a["B"].mean() > 0.5

    def test_cuda_falls_back_to_cpu(self, event_df):
        model = XGBoostNextEvent(
            min_position=0, **(self.FAST | {"device": "cuda"})
        ).fit(event_df)
        assert model.model is not None
        assert np.allclose(model.predict_proba(event_df).sum(axis=1), 1.0)
