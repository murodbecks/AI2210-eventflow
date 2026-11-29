"""Tests for eventflow.main: run loop, model registry, processor hook, tracking."""

import pytest

from eventflow.main import log_history, make_model, run
from eventflow.modeling import CatBoostNextEvent, MarginalModel
from eventflow.processing import DataProcessor
from eventflow.utils import load_env


class TestMakeModel:
    def test_registry_names(self):
        for name in (
            "catboost",
            "mlp",
            "gru",
            "transformer",
            "marginal",
            "previous_event",
        ):
            model = make_model(name)
            assert hasattr(model, "fit")

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            make_model("does_not_exist")


class TestRun:
    def test_marginal_run_reports_metrics_and_baselines(self, synth_factory):
        df = synth_factory(seed=1, n_sequences=6, length=10)
        result = run(
            MarginalModel(),
            df=df,
            n_val_sequences=2,
            early_stop_fraction=0.2,
            test_min_position=2,
        )
        assert set(result) == {"model", "metrics", "baselines", "classes"}
        for metrics in (result["metrics"], *result["baselines"].values()):
            assert metrics["n"] > 0
            assert 0.0 < metrics["log_loss"]
        # Identical rows: baseline and model report the same row counts.
        assert result["metrics"]["n"] == result["baselines"]["marginal"]["n"]

    def test_processor_passthrough_keeps_framing_columns(self, synth_factory):
        df = synth_factory(seed=2, n_sequences=6, length=10)
        processor = DataProcessor(
            numerical_imputer="none",
            categorical_imputer="none",
            categorical_encoder="none",
            scaler="none",
        )
        result = run(
            MarginalModel(),
            df=df,
            processor=processor,
            n_val_sequences=2,
            early_stop_fraction=0.2,
            test_min_position=2,
        )
        assert result["metrics"]["n"] > 0


class TestTracking:
    def test_catboost_history_and_importance_after_fit(self, event_df):
        model = CatBoostNextEvent(min_position=0, iterations=5, learning_rate=0.3)
        model.fit(event_df, eval_histories=event_df)
        assert set(model.history_) <= {"train", "holdout"}
        assert len(model.history_["train"]) == 5
        assert len(model.history_["holdout"]) == 5
        importance = model.feature_importance()
        assert len(importance) == model._build_features(event_df).shape[1]

    def test_log_history_interleaves_series_monotonically(self, event_df):
        class FakeTracker:
            def __init__(self):
                self.steps = []

            def log(self, payload, step=None):
                assert not self.steps or step > self.steps[-1], "step regressed"
                self.steps.append(step)

        tracker = FakeTracker()
        model = CatBoostNextEvent(min_position=0, iterations=4, learning_rate=0.3)
        model.fit(event_df, eval_histories=event_df)
        log_history(tracker, model)
        assert tracker.steps == sorted(tracker.steps)
        assert len(tracker.steps) == max(
            len(model.history_["train"]), len(model.history_.get("holdout", []))
        )

    def test_load_env_sets_and_does_not_overwrite(self, tmp_path, monkeypatch):
        env = tmp_path / ".env"
        env.write_text('WANDB_API_KEY="abc123"\n# comment\nEMPTY=\n')
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        values = load_env(env)
        assert values["WANDB_API_KEY"] == "abc123"
        import os

        assert os.environ["WANDB_API_KEY"] == "abc123"
        monkeypatch.setenv("WANDB_API_KEY", "existing")
        load_env(env)
        assert os.environ["WANDB_API_KEY"] == "existing"
