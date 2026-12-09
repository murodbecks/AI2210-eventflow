"""Tests for eventflow.main: run loop, model registry, tracking, tuning."""

import numpy as np
import pandas as pd
import pytest

from eventflow.main import (
    PRUNE_AFTER,
    SEARCH_SPACES,
    generate,
    log_run,
    make_model,
    predict_test,
    run,
    split_frames,
    suggest,
    tracked,
    train,
    tune,
)
from eventflow.modeling import (
    CatBoostNextEvent,
    GRUNextEvent,
    MarginalModel,
    PreviousEventModel,
)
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
        assert set(result) == {"model", "metrics", "baselines", "classes", "splits"}
        assert set(result["splits"]) == {"train", "early_stop", "val"}
        for metrics in (result["metrics"], *result["baselines"].values()):
            assert metrics["n"] > 0
            assert 0.0 < metrics["log_loss"]
        # Identical rows: baseline and model report the same row counts.
        assert result["metrics"]["n"] == result["baselines"]["marginal"]["n"]

    def test_split_frames_are_disjoint_whole_sequences(self, synth_factory):
        df = synth_factory(seed=1, n_sequences=12, length=8)
        splits = split_frames(df, n_val_sequences=3, early_stop_fraction=0.25)
        ids = {name: set(part["sequence_id"]) for name, part in splits.items()}
        assert set(ids) == {"train", "early_stop", "val"}
        assert set.union(*ids.values()) == set(df["sequence_id"])
        assert sum(map(len, ids.values())) == 12  # pairwise disjoint
        assert all(len(part) == 8 * len(ids[name]) for name, part in splits.items())


class TestGenerate:
    def test_rollout_is_scored_inside_the_validation_run(
        self, synth_factory, monkeypatch
    ):
        """``val/*`` and ``gen/*`` land in one tracker run, and the continuations
        start from the held-out (validation) prefixes."""

        class FakeTracker:
            def __init__(self):
                self.logged = {}
                self.finished = False

            def log(self, payload, step=None):
                self.logged.update(payload)

            def finish(self):
                self.finished = True

        tracker = FakeTracker()
        monkeypatch.setattr("eventflow.main.tracker_start", lambda *a, **k: tracker)
        df = synth_factory(seed=1, n_sequences=6, length=100)
        state = generate(
            PreviousEventModel(), "g", df, steps=5, n_samples=2, n_val_sequences=2
        )
        assert set(state) == {"generated", "real", "examples", "diagnostics", "val"}
        held_out = set(split_frames(df, n_val_sequences=2)["val"]["sequence_id"])
        assert set(state["real"]["sequence_id"]) == held_out
        assert state["real"].groupby("sequence_id").size().eq(5).all()
        assert len(state["generated"]) == len(held_out) * 2 * 5  # x samples x steps
        assert all(np.isfinite(value) for value in state["diagnostics"].values())
        assert list(state["examples"].columns[:3]) == ["sequence_id", "prefix", "real"]
        assert {"val/log_loss", "gen/js_bigram", "gen/examples"} <= set(tracker.logged)
        assert tracker.finished

    def test_unrollable_generator_is_refused_before_training(
        self, synth_factory, monkeypatch
    ):
        """A generator that reads sensors or timestamps fails up front — not after
        it has trained."""

        def never(*args, **kwargs):
            raise AssertionError("the model must not be trained")

        monkeypatch.setattr("eventflow.main.run", never)
        df = synth_factory(seed=1, n_sequences=6, length=100)
        with pytest.raises(ValueError, match="a generated event carries only its type"):
            generate(
                make_model("gru"), "g", df, steps=5, n_val_sequences=2, track=False
            )


class TestTracking:
    def test_catboost_history_and_importance_after_fit(self, event_df):
        model = CatBoostNextEvent(skip_first=0, iterations=5, learning_rate=0.3)
        model.fit(event_df, eval_histories=event_df)
        assert set(model.history_) <= {"train", "holdout"}
        assert len(model.history_["train"]) == 5
        assert len(model.history_["holdout"]) == 5
        importance = model.feature_importance()
        assert len(importance) == model._frame(event_df).shape[1]

    def test_log_run_replays_curves_in_order_then_the_report(self, event_df):
        """CatBoost cannot stream: one curve payload per iteration, in step
        order, then the validation report with its per-class costs."""
        calls = []

        class Recorder:
            def log(self, payload, step=None):
                calls.append((step, set(payload)))

        model = CatBoostNextEvent(skip_first=0, iterations=4, learning_rate=0.3)
        result = run(model, df=event_df, n_val_sequences=1, test_min_position=0)
        log_run(Recorder(), model, result)
        assert [step for step, _ in calls] == [0, 1, 2, 3, None, None]
        assert calls[0][1] == {"train/loss", "train/holdout_loss"}
        assert {
            "val/log_loss",
            "features/class_cost_A",
        } <= calls[4][1]
        assert set(calls[5][1]) == {"features/importance"}

    def test_tracked_finishes_the_run_and_leaves_the_model_clean(self, monkeypatch):
        class FakeTracker:
            def __init__(self):
                self.logged = {}
                self.finished = False

            def log(self, payload, step=None):
                self.logged.update(payload)

            def finish(self):
                self.finished = True

        tracker = FakeTracker()
        monkeypatch.setattr("eventflow.main.tracker_start", lambda *a, **k: tracker)
        model = MarginalModel()
        with tracked(model, "m", {}) as live:
            assert live is tracker
            model.logger({"train/loss": 1.0}, step=0)
        assert tracker.logged == {"train/loss": 1.0}
        assert tracker.finished and model.logger is None

        # an untracked run hands out no tracker; a crash still cleans up
        with pytest.raises(RuntimeError), tracked(model, "m", {}, track=False) as none:
            assert none is None
            raise RuntimeError
        assert model.logger is None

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


class TestPredictTest:
    """The final protocol, on synthetic data and synthetic labels only."""

    @staticmethod
    def _frames(synth_factory):
        df = synth_factory(seed=1, n_sequences=8, length=12)
        return df[df["sequence_id"] < "S5"], df[df["sequence_id"] >= "S5"]

    def test_writes_predictions_and_scores_only_when_asked(
        self, synth_factory, tmp_path, monkeypatch
    ):
        train, test = self._frames(synth_factory)
        ids = sorted(test["sequence_id"].unique())
        labels = tmp_path / "labels.csv"
        labels.write_text(
            "sequence_id,next_event\n" + "".join(f"{sid},A\n" for sid in ids)
        )
        monkeypatch.setattr("eventflow.main.PREDICTIONS_DIR", tmp_path / "predictions")
        model = MarginalModel()

        out = predict_test(model, "m", train, test, labels_path=labels, track=False)
        saved = pd.read_csv(out["path"], index_col="sequence_id")
        assert sorted(saved.index) == ids  # one row per test sequence
        assert out["log_loss"] is None

        scored = predict_test(
            model, "m", train, test, score=True, labels_path=labels, track=False
        )
        # every label is A: the loss is the mean of -log p(A) that was saved
        assert scored["log_loss"] == pytest.approx(-np.log(saved["A"]).mean())

    def test_scored_run_logs_the_final_loss_to_wandb(
        self, synth_factory, tmp_path, monkeypatch
    ):
        calls = []

        class FakeTracker:
            def __init__(self):
                self.logged = {}
                self.finished = False

            def log(self, payload, step=None):
                self.logged.update(payload)

            def finish(self):
                self.finished = True

        tracker = FakeTracker()

        def tracker_start(name, config, group=None, project=None):
            calls.append(name)
            return tracker

        monkeypatch.setattr("eventflow.main.tracker_start", tracker_start)
        monkeypatch.setattr("eventflow.main.PREDICTIONS_DIR", tmp_path / "predictions")
        train, test = self._frames(synth_factory)
        labels = tmp_path / "labels.csv"
        labels.write_text(
            "sequence_id,next_event\n"
            + "".join(f"{sid},A\n" for sid in sorted(test["sequence_id"].unique()))
        )
        out = predict_test(
            MarginalModel(), "m", train, test, score=True, labels_path=labels
        )
        assert calls == ["m-test"]
        assert tracker.logged == {"test/log_loss": out["log_loss"]}
        assert tracker.finished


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

    def test_rollout_through_the_cli(self, synth_factory, monkeypatch):
        """``--rollout`` reaches generate(): a validation run plus the rollout."""
        import eventflow.main as main_module

        monkeypatch.setattr(
            main_module,
            "load_histories",
            lambda: synth_factory(seed=3, n_sequences=6, length=100),
        )
        main_module.main(
            [
                "--model",
                "previous_event",
                "--no-track",
                "--n-val-sequences",
                "2",
                "--rollout",
                "5",
                "--samples",
                "2",
            ]
        )

    def test_test_flag_reaches_the_final_protocol(
        self, synth_factory, tmp_path, monkeypatch
    ):
        import eventflow.main as main_module

        test_path = tmp_path / "test.csv"
        synth_factory(seed=3, n_sequences=2, length=12).to_csv(test_path, index=False)
        monkeypatch.setattr(main_module, "TEST_DATA_PATH", test_path)
        monkeypatch.setattr(
            main_module,
            "load_histories",
            lambda: synth_factory(seed=1, n_sequences=4, length=12),
        )
        calls = []
        monkeypatch.setattr(
            main_module,
            "predict_test",
            lambda model, name, train, test, **kwargs: calls.append(
                (name, len(train), len(test), kwargs)
            ),
        )
        main_module.main(
            ["--model", "marginal", "--test", "--score-test", "--name", "final"]
        )
        name, n_train, n_test, kwargs = calls[0]
        assert (name, n_train, n_test) == ("final", 4 * 12, 2 * 12)
        assert kwargs["score"] is True and kwargs["track"] is True

    def test_rollout_is_refused_with_test(self, monkeypatch):
        """The rollout starts from held-out training prefixes, never from --test."""
        import eventflow.main as main_module

        def never():
            raise AssertionError("--test must not start running")

        monkeypatch.setattr(main_module, "load_histories", never)
        with pytest.raises(SystemExit, match="--rollout"):
            main_module.main(
                ["--model", "marginal", "--test", "--rollout", "5", "--no-track"]
            )
