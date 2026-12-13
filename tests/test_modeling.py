"""Tests for eventflow.modeling: target, baselines, CatBoost, causality guard."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import torch

from eventflow.modeling import (
    CatBoostNextEvent,
    MarginalModel,
    MLPNextEvent,
    PreviousEventModel,
    _lr_schedule,
    make_model,
    next_event_type,
)
from eventflow.processing import HISTORY_GROUPS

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
        model = CatBoostNextEvent(skip_first=0, **FAST_PARAMS).fit(event_df)
        proba = model.predict_proba(event_df)
        assert isinstance(proba, pd.DataFrame)
        assert list(proba.columns) == model.classes_
        assert proba.index.equals(event_df.index)
        assert (proba.to_numpy() >= 0).all()
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_learns_deterministic_chain(self):
        df = _chain_df()
        model = CatBoostNextEvent(n_lags=2, skip_first=0, **FAST_PARAMS).fit(df)
        proba = model.predict_proba(df)
        after_a = proba[df["event_type"] == "A"]
        assert after_a["B"].mean() > 0.5

    def test_default_inputs_and_raw_only(self, event_df):
        full = CatBoostNextEvent()._frame(event_df)
        assert {"temperature_reading", "position", "log_gap", "event_lag_4"} <= set(
            full
        )
        assert not {"sequence_id", "event_index", "timestamp", "subsystem"} & set(full)

        raw = CatBoostNextEvent(inputs=("raw",), skip_first=0, **FAST_PARAMS)
        assert not any("_lag_" in column for column in raw._frame(event_df).columns)
        assert np.allclose(raw.fit(event_df).predict_proba(event_df).sum(axis=1), 1.0)
        assert raw.config["inputs"] == ["raw"]

    def test_causality_future_and_other_sequences(self, event_df):
        """Row t's prediction must not change when the future or neighbours do."""
        model = CatBoostNextEvent(skip_first=0, **FAST_PARAMS).fit(event_df)
        assert_predictions_are_causal(model, event_df)


def assert_predictions_are_causal(model, event_df: pd.DataFrame) -> None:
    """Appending a future / mutating another sequence never moves past rows."""
    proba_before = model.predict_proba(event_df)

    # Append four genuine future rows to S0 (event_index past its end).
    s0 = event_df[event_df["sequence_id"] == "S0"]
    future = s0.tail(4).copy()
    future["event_index"] = s0["event_index"].max() + 1 + np.arange(4)
    future["event_type"] = "Z"
    future["timestamp"] = s0["timestamp"].max() + 1.0 + np.arange(4)
    mutated = pd.concat([event_df, future], ignore_index=True)
    mutated.loc[mutated["sequence_id"] == "S1", "event_type"] = "Z"
    mutated.loc[mutated["sequence_id"] == "S1", "timestamp"] += 50.0
    mutated.loc[mutated["sequence_id"] == "S1", "temperature_reading"] = 9.0

    proba_after = model.predict_proba(mutated)
    # S1's own rows legitimately changed; S0 (future appended) and the
    # untouched S2 must be identical.
    stable = event_df["sequence_id"].isin(["S0", "S2"]).to_numpy()
    assert np.allclose(
        proba_before[stable].to_numpy(),
        proba_after.iloc[: len(event_df)][stable].to_numpy(),
    )


class TestHistoryFeatures:
    """History feature groups are inputs: ``inputs=("raw", "lags", <groups>)``."""

    def test_selected_groups_only(self, event_df):
        columns = (
            CatBoostNextEvent(
                inputs=("raw", "window_shares", "streaks"), window_sizes=(3,)
            )
            ._frame(event_df)
            .columns
        )
        assert {"share_A_w3", "share_C_w3", "event_streak_len"} <= set(columns)
        assert "dt_last" not in columns  # group not selected
        with pytest.raises(ValueError, match="Unknown inputs"):
            CatBoostNextEvent(inputs=("raw", "nope"))._frame(event_df)

    def test_class_vocabulary_stays_pinned_after_fit(self, event_df):
        model = CatBoostNextEvent(
            inputs=("raw", "window_shares"),
            window_sizes=(3,),
            skip_first=0,
            **FAST_PARAMS,
        ).fit(event_df)
        without_c = event_df[event_df["event_type"] != "C"]
        # The same per-class columns are built at predict time, even when a
        # class is absent from the frame being scored.
        assert "share_C_w3" in model._frame(without_c)
        proba = model.predict_proba(without_c)
        assert list(proba.columns) == model.classes_
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_catboost_causality_with_all_groups(self, event_df):
        model = CatBoostNextEvent(
            inputs=("raw", "lags", *HISTORY_GROUPS), skip_first=0, **FAST_PARAMS
        ).fit(event_df)
        assert_predictions_are_causal(model, event_df)

    def test_mlp_consumes_history_features_and_is_the_network(self, event_df):
        fast = {
            "skip_first": 0,
            "hidden": (16,),
            "epochs": 5,
            "patience": 5,
            "batch_size": 64,
            "lr": 0.01,
            "inputs": ("raw", "lags", *HISTORY_GROUPS),
        }
        model = MLPNextEvent(**fast).fit(event_df)
        proba = model.predict_proba(event_df)
        assert list(proba.columns) == model.classes_
        assert np.isfinite(proba.to_numpy()).all()
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert isinstance(model, torch.nn.Module)  # the model is the network
        assert sum(parameter.numel() for parameter in model.parameters()) > 0
        assert model.config["inputs"] == list(fast["inputs"])


class TestDeepModels:
    # Tiny CPU training configs; the suite must not need a GPU.
    MLP_FAST: ClassVar[dict] = {
        "skip_first": 0,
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


def _mean_cost(model, df: pd.DataFrame) -> float:
    """Mean -log p(true next event) over all transitions, via predict_proba."""
    proba = model.predict_proba(df)
    y = next_event_type(df)
    keep = y.notna()
    p = proba[keep].to_numpy()[
        np.arange(keep.sum()), y[keep].map(model.classes_.index).to_numpy()
    ]
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


def _tiny(name: str, **overrides):
    """A tiny CPU configuration of a sequence model."""
    fast = {"skip_first": 0, "epochs": 3, "patience": 3, "batch_size": 4, "lr": 0.02}
    small = (
        {"hidden": 8, "layers": 1, "emb_dim": 4}
        if name == "gru"
        else {"d_model": 16, "layers": 1, "heads": 2}
    )
    return make_model(name, **{**fast, **small, **overrides})


SEQUENCE_MODELS = [
    ("gru", {}),
    ("transformer", {"numeric_tokens": "linear"}),
    ("transformer", {"numeric_tokens": "bins"}),
    ("transformer", {"numeric_tokens": "patch"}),
]


class TestSequenceModels:
    """The prediction path is tested as hard as the training path: an earlier
    GRU trained to a 1.48 holdout loss and scored 30 on validation because
    ``predict_proba`` handed rows back misaligned."""

    @pytest.mark.parametrize("name, overrides", SEQUENCE_MODELS)
    def test_contract_and_row_order_invariance(self, event_df, name, overrides):
        model = _tiny(name, **overrides).fit(event_df)
        proba = model.predict_proba(event_df)
        assert list(proba.columns) == model.classes_
        assert proba.index.equals(event_df.index)
        assert np.isfinite(proba.to_numpy()).all() and (proba.to_numpy() > 0).all()
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert set(model.history_) == {"train", "holdout", "holdout_steps"}

        # Any row order gives the same per-row probabilities (real frames are
        # sorted; this one is not), and unseen categories / missing sensors
        # are tolerated.
        shuffled = event_df.sample(frac=1.0, random_state=1)
        pd.testing.assert_frame_equal(
            model.predict_proba(shuffled), proba.loc[shuffled.index]
        )
        odd = shuffled.copy()
        odd["severity"] = 99
        odd["operator_group"] = "G9"
        odd["load_reading"] = np.nan
        odd_proba = model.predict_proba(odd)
        assert np.isfinite(odd_proba.to_numpy()).all()
        assert np.allclose(odd_proba.sum(axis=1), 1.0)

    @pytest.mark.parametrize("name, overrides", SEQUENCE_MODELS)
    def test_causality(self, event_df, name, overrides):
        model = _tiny(name, **overrides).fit(event_df)
        assert_predictions_are_causal(model, event_df)

    @pytest.mark.parametrize("name, overrides", SEQUENCE_MODELS)
    def test_predict_path_matches_training_path(self, event_df, name, overrides):
        """Scoring the early-stopping rows through ``predict_proba`` reproduces
        the holdout loss the trainer computed."""
        model = _tiny(name, **overrides).fit(event_df, eval_histories=event_df)
        assert _mean_cost(model, event_df) == pytest.approx(
            min(model.history_["holdout"]), abs=1e-3
        )

    @pytest.mark.parametrize("name, overrides", SEQUENCE_MODELS)
    def test_learns_a_deterministic_cycle(self, name, overrides):
        df = _chain_df(n_sequences=3, length=30)  # A -> B -> C -> A ...
        model = _tiny(
            name,
            epochs=80,
            patience=80,
            batch_size=1,
            lr=0.05,
            dropout=0.0,
            **overrides,
        ).fit(df)
        assert _mean_cost(model, df) < 0.3 < np.log(3)

    def test_history_features_reach_the_gru_input(self, event_df):
        raw = _tiny("gru", inputs=("raw",)).fit(event_df)
        hybrid = _tiny("gru", inputs=("raw", "window_shares", "streaks")).fit(event_df)
        assert "share_A_w10" in hybrid.processor_.feature_columns_in_
        assert "share_A_w10" not in raw.processor_.feature_columns_in_
        # per-class columns stay pinned when a class is absent at predict time
        without_c = event_df[event_df["event_type"] != "C"]
        assert np.allclose(hybrid.predict_proba(without_c).sum(axis=1), 1.0)
        with pytest.raises(ValueError, match="lags"):
            _tiny("gru", inputs=("raw", "lags"))

    def test_lags_and_features_reach_the_transformer_input(self, event_df):
        model = _tiny("transformer", n_lags=3, inputs=("raw", "lags", "window_shares"))
        columns = model.fit(event_df).processor_.feature_columns_in_
        assert {"event_lag_0", "event_lag_2", "share_A_w10"} <= set(columns)
        assert "n_lags" in model.config and "inputs" in model.config
        with pytest.raises(ValueError, match="numeric_tokens must be"):
            _tiny("transformer", numeric_tokens="magic")

    def test_transformer_without_lags_and_with_warmup_schedule(self, event_df):
        model = _tiny(
            "transformer", n_lags=0, schedule="warmup_cosine", grad_clip=1.0
        ).fit(event_df)
        assert not any("_lag_" in c for c in model.processor_.feature_columns_in_)
        assert np.allclose(model.predict_proba(event_df).sum(axis=1), 1.0)
        with pytest.raises(ValueError, match="schedule must be"):
            _tiny("gru", schedule="magic").fit(event_df)

    def test_warmup_cosine_schedule_shape(self):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        assert _lr_schedule(optimizer, "constant", 100) is None
        scheduler = _lr_schedule(optimizer, "warmup_cosine", total_steps=100)
        initial = optimizer.param_groups[0]["lr"]
        learning_rates = []
        for _ in range(100):
            scheduler.step()
            learning_rates.append(optimizer.param_groups[0]["lr"])
        assert initial == pytest.approx(0.2)  # 5 warmup steps: 1/5
        assert learning_rates[0] == pytest.approx(0.4)
        assert max(learning_rates) == pytest.approx(1.0)
        assert learning_rates[-1] == pytest.approx(0.0, abs=1e-3)  # cosine floor
        assert learning_rates == sorted(learning_rates[:4]) + sorted(
            learning_rates[4:], reverse=True
        )


def test_gru_sensor_cleaning_adds_flags_and_keeps_contract(event_df):
    model = _tiny("gru", spike_k=3, spike_fill="last", fill="ewma").fit(event_df)
    columns = set(model.processor_.feature_columns_in_)
    assert "was_spike_temperature_reading" in columns
    assert "was_blank_temperature_reading" in columns
    assert model.config["spike_k"] == 3 and model.config["fill"] == "ewma"
    proba = model.predict_proba(event_df)
    assert proba.index.equals(event_df.index)
    assert np.allclose(proba.sum(axis=1), 1.0)
    clipped = _tiny("gru", clip=0.01).fit(event_df)
    assert not any(c.startswith("was_") for c in clipped.processor_.feature_columns_in_)
