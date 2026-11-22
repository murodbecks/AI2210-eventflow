"""Tests for eventflow.modeling: target, baselines, CatBoost, causality guard."""

from typing import ClassVar

import numpy as np
import pandas as pd

from eventflow.modeling import (
    CatBoostNextEvent,
    MarginalModel,
    PreviousEventModel,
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

    def test_default_uses_all_columns_and_context_only_does_not(self, event_df):
        full = CatBoostNextEvent(min_position=0)._build_features(event_df)
        assert "temperature_reading" in full.columns
        assert "event_index" in full.columns
        assert "sequence_id" not in full.columns

        core = CatBoostNextEvent(min_position=0, context_only=True)._build_features(
            event_df
        )
        assert "temperature_reading" not in core.columns
        assert "subsystem" in core.columns
        assert "event_lag_0" in core.columns

        fitted = CatBoostNextEvent(
            min_position=0, context_only=True, **FAST_PARAMS
        ).fit(event_df)
        assert np.allclose(fitted.predict_proba(event_df).sum(axis=1), 1.0)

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


class TestDeepModels:
    # Tiny CPU training configs; the suite must not need a GPU.
    MLP_FAST: ClassVar[dict] = {
        "min_position": 0,
        "hidden": (16,),
        "epochs": 30,
        "patience": 5,
        "batch_size": 64,
        "lr": 0.01,
    }

    def test_mlp_contract_and_learning(self, event_df):
        from eventflow.modeling import MLPNextEvent

        model = MLPNextEvent(**self.MLP_FAST).fit(event_df)
        proba = model.predict_proba(event_df)
        assert list(proba.columns) == model.classes_
        assert proba.index.equals(event_df.index)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert set(model.history_) <= {"train", "holdout", "holdout_steps"}
        assert model.history_["train"]  # per-batch losses recorded
        assert len(model.history_["holdout_steps"]) == len(model.history_["holdout"])
        # holdout marks land on epoch boundaries (multiples of batch count)
        assert all(s > 0 for s in model.history_["holdout_steps"])
        after_a = proba[event_df["event_type"] == "A"]
        assert after_a["B"].mean() > after_a["A"].mean()

    def test_live_logger_receives_step_updates(self, event_df):
        from eventflow.modeling import MLPNextEvent

        received = []

        def logger(payload, step):
            received.append((step, payload))

        model = MLPNextEvent(**self.MLP_FAST)
        model.logger = logger
        model.fit(event_df, eval_histories=event_df)
        model.logger = None
        assert model.history_live_ is True
        train_events = [p for _, p in received if "train/loss" in p]
        holdout_events = [p for _, p in received if "train/holdout_loss" in p]
        steps = [s for s, _ in received]
        assert len(train_events) >= len(holdout_events)  # batches outnumber epochs
        assert steps == sorted(steps)  # monotonically increasing
