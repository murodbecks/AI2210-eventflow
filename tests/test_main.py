"""Tests for eventflow.main: run loop, model registry, tracking, tuning."""

import numpy as np
import pytest

from eventflow.main import (
    PRUNE_AFTER,
    SEARCH_SPACES,
    log_history,
    make_model,
    run,
    suggest,
    train,
    tune,
)
from eventflow.modeling import CatBoostNextEvent, GRUNextEvent, MarginalModel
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


class TestTracking:
    def test_catboost_history_and_importance_after_fit(self, event_df):
        model = CatBoostNextEvent(skip_first=0, iterations=5, learning_rate=0.3)
        model.fit(event_df, eval_histories=event_df)
        assert set(model.history_) <= {"train", "holdout"}
        assert len(model.history_["train"]) == 5
        assert len(model.history_["holdout"]) == 5
        importance = model.feature_importance()
        assert len(importance) == model._frame(event_df).shape[1]

    def test_log_history_interleaves_series_monotonically(self, event_df):
        class FakeTracker:
            def __init__(self):
                self.steps = []

            def log(self, payload, step=None):
                assert not self.steps or step > self.steps[-1], "step regressed"
                self.steps.append(step)

        tracker = FakeTracker()
        model = CatBoostNextEvent(skip_first=0, iterations=4, learning_rate=0.3)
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


class TestTuning:
    def test_every_space_instantiates_its_model(self):
        import optuna

        for name, space in SEARCH_SPACES.items():
            study = optuna.create_study(direction="minimize")
            params = suggest(study.ask(), space)
            assert set(params) == set(space)
            model = make_model(name, **params)  # every suggestion is a valid model
            assert model.config
        with pytest.raises(ValueError, match="Unknown search kind"):
            suggest(study.ask(), {"x": (0, 1, "magic")})

    def test_tune_runs_trials_and_picks_the_best(self, synth_factory):
        # 100-event sequences: transitions past skip_first=50 and the test-like
        # view (>= 90 events) are both non-empty
        df = synth_factory(seed=1, n_sequences=8, length=100)
        best = tune(
            "gru",
            df,
            n_trials=3,
            study_name="tiny",
            n_val_sequences=2,
            track=False,
            fixed={"epochs": 3},
        )
        assert np.isfinite(best["best_log_loss"])
        assert set(best["best_params"]) == set(SEARCH_SPACES["gru"])
        assert isinstance(best["best_params"]["inputs"], tuple)  # real values

    def test_pruned_trial_stops_training_after_the_report(self, event_df):
        from optuna import TrialPruned

        class PruneAfterTwoEpochs:
            number = 0

            def __init__(self):
                self.reports = []

            def report(self, value, step):
                self.reports.append((step, value))

            def should_prune(self):
                return len(self.reports) >= 2

        trial = PruneAfterTwoEpochs()
        model = GRUNextEvent(skip_first=0, epochs=8, hidden=8, layers=1)
        with pytest.raises(TrialPruned):
            train(
                model, "pruned", event_df, n_val_sequences=1, track=False, trial=trial
            )
        # reported from PRUNE_AFTER on, one report per epoch, then pruned
        assert [step for step, _ in trial.reports] == [PRUNE_AFTER, PRUNE_AFTER + 1]


class TestProjectFlag:
    def test_train_logs_to_the_requested_project(self, synth_factory, monkeypatch):
        calls = []

        def fake_tracker_start(name, config, group=None, project=None):
            calls.append((name, group, project))

        monkeypatch.setattr("eventflow.main.tracker_start", fake_tracker_start)
        df = synth_factory(seed=1, n_sequences=4, length=100)  # long enough to score
        train(
            MarginalModel(),
            "m",
            df,
            n_val_sequences=1,
            track=True,
            group="g",
            project="eventflow-tuning",
        )
        assert calls == [("m", "g", "eventflow-tuning")]


class TestTuningStorage:
    @pytest.mark.parametrize("name", sorted(SEARCH_SPACES))
    def test_categorical_choices_survive_persistent_storage(self, tmp_path, name):
        """TPE models the parameters from trial 10 on: a sqlite round-trip must
        not change the categorical choices (tuples become lists in JSON)."""
        import optuna

        space = SEARCH_SPACES[name]
        study = optuna.create_study(
            direction="minimize", storage=f"sqlite:///{tmp_path / 'tune.db'}"
        )
        study.optimize(lambda trial: float(len(suggest(trial, space))), n_trials=12)
        assert all(trial.state.is_finished() for trial in study.trials)


class TestCli:
    def test_plain_validation_run_through_the_cli(self, synth_factory, monkeypatch):
        """The CLI's plain-run path (not --tune, not --test) must reach train()."""
        import eventflow.main as main_module

        monkeypatch.setattr(
            main_module,
            "load_histories",
            lambda: synth_factory(seed=3, n_sequences=6, length=100),
        )
        main_module.main(
            ["--model", "marginal", "--no-track", "--n-val-sequences", "2"]
        )
