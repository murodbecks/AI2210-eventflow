"""Tests for eventflow.main: run loop, model registry, processor hook."""

import pytest

from eventflow.main import make_model, run
from eventflow.modeling import MarginalModel
from eventflow.processing import DataProcessor


class TestMakeModel:
    def test_registry_names(self):
        for name in ("catboost", "marginal", "previous_event"):
            model = make_model(name)
            assert hasattr(model, "fit")

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            make_model("gru")


class TestRun:
    def test_marginal_run_reports_metrics_and_baselines(self, synth_factory):
        df = synth_factory(seed=1, n_sequences=6, length=10)
        result = run(MarginalModel(), df=df, n_val_sequences=2, early_stop_fraction=0.2)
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
        )
        assert result["metrics"]["n"] > 0
