"""Fast tests for test-like metrics, error analysis, calibration, model
persistence, seed aggregation and the final train/predict/evaluate pipeline."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from eventflow.calibration import apply_temperature, fit_temperature
from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import (
    ExperimentResult,
    run_experiment,
    run_seeds,
    summarize_seeds,
)
from eventflow.features import build_features
from eventflow.final import evaluate_predictions, predict_sequences, train_final_model
from eventflow.framing import make_transitions
from eventflow.models.catboost_model import CatBoostNextEvent
from eventflow.validation import (
    confusion_counts,
    log_loss_report,
    loss_by_position,
    multiclass_log_loss,
)

CLASSES = ["A", "B", "C"]

SMALL_FEATURES = FeatureConfig(
    feature_groups=("last_events", "streaks", "window_shares", "gaps"),
    window_sizes=(5,),
    use_cache=False,
)


def many_sequences(synth_factory, n_blocks: int = 3, length: int = 16) -> pd.DataFrame:
    """Stack 3-sequence synthetic blocks into one frame with unique ids."""
    blocks = []
    for b in range(n_blocks):
        block = synth_factory(seed=100 + b, n_sequences=3, length=length)
        block["sequence_id"] = f"B{b}-" + block["sequence_id"]
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def tiny_config(**overrides) -> ExperimentConfig:
    settings = {
        "name": "tiny",
        "features": SMALL_FEATURES,
        "min_position": 0,
        "n_val_sequences": 3,
        "eval_fraction": 0.34,
        "model": {"iterations": 30, "depth": 3, "early_stopping_rounds": 5},
        "use_wandb": False,
    }
    return ExperimentConfig(**(settings | overrides))


def uniformish_proba(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(len(CLASSES)), size=n)
    return pd.DataFrame(p, columns=CLASSES)


def test_log_loss_report_test_like_subset():
    y = pd.Series(["A", "B", "C", "A"])
    proba = uniformish_proba(4)
    positions = pd.Series([10, 88, 89, 200])
    report = log_loss_report(y, proba, CLASSES, positions=positions)
    like = positions >= 89
    assert report["n_test_like"] == 2
    assert report["log_loss_test_like"] == pytest.approx(
        multiclass_log_loss(y[like], proba[like], CLASSES)
    )


def test_loss_by_position_buckets_cover_all_rows():
    y = pd.Series(["A", "B", "C", "A", "B"])
    proba = uniformish_proba(5, seed=1)
    positions = pd.Series([0, 49, 50, 120, 400])
    table = loss_by_position(y, proba, CLASSES, positions, edges=(0, 50, 89, 150))
    assert table["positions"].tolist() == ["0-49", "50-88", "89-149", "150+"]
    assert table["n"].sum() == len(y)


def test_confusion_counts_uses_argmax():
    y = pd.Series(["A", "A", "B"])
    proba = pd.DataFrame(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]], columns=CLASSES
    )
    table = confusion_counts(y, proba, CLASSES)
    assert table.loc["A", "A"] == 1
    assert table.loc["A", "B"] == 1
    assert table.loc["B", "B"] == 1
    assert table.to_numpy().sum() == 3
    assert list(table.columns) == CLASSES


def test_apply_temperature_one_is_identity_and_rows_sum_to_one():
    proba = uniformish_proba(20, seed=2)
    assert np.allclose(apply_temperature(proba, 1.0), proba)
    soft = apply_temperature(proba, 3.0)
    assert np.allclose(soft.sum(axis=1), 1.0)
    # Softening moves every row towards uniform.
    assert (soft.max(axis=1) <= proba.max(axis=1) + 1e-12).all()


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(4000, len(CLASSES)))
    true_p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = pd.Series([CLASSES[rng.choice(len(CLASSES), p=row)] for row in true_p])
    sharp = np.exp(2.0 * logits)
    overconfident = pd.DataFrame(
        sharp / sharp.sum(axis=1, keepdims=True), columns=CLASSES
    )
    temperature = fit_temperature(overconfident, labels, CLASSES)
    assert temperature == pytest.approx(2.0, rel=0.15)
    calibrated = apply_temperature(overconfident, temperature)
    assert multiclass_log_loss(labels, calibrated, CLASSES) < multiclass_log_loss(
        labels, overconfident, CLASSES
    )


def test_catboost_early_stopping_and_save_load_roundtrip(synth_factory, tmp_path):
    df = many_sequences(synth_factory)
    config = replace(SMALL_FEATURES, event_classes=tuple(CLASSES))
    features = build_features(df, config)
    ids = sorted(df["sequence_id"].unique())
    X_fit, y_fit, _, _ = make_transitions(features, df, sequence_ids=ids[:6])
    X_eval, y_eval, _, _ = make_transitions(features, df, sequence_ids=ids[6:])

    model = CatBoostNextEvent(
        iterations=200, depth=3, learning_rate=0.3, early_stopping_rounds=5
    ).fit(X_fit, y_fit, X_eval, y_eval)
    assert model.best_iteration_ is not None
    assert 0 <= model.best_iteration_ < 200

    path = model.save(tmp_path / "m.cbm", extra={"temperature": 1.3})
    loaded = CatBoostNextEvent.load(path)
    assert loaded.classes_ == model.classes_
    assert loaded.best_iteration_ == model.best_iteration_
    pd.testing.assert_frame_equal(
        loaded.predict_proba(X_eval), model.predict_proba(X_eval)
    )


def fake_result(name: str, seed: int, loss: float) -> ExperimentResult:
    config = ExperimentConfig(name=name, seed=seed, use_wandb=False)
    return ExperimentResult(
        config=config,
        metrics={"log_loss": loss, "log_loss_test_like": loss - 0.1},
        classes=CLASSES,
    )


def test_summarize_seeds_mean_std_and_order():
    results = [
        fake_result("E2", 42, 1.0),
        fake_result("E2", 43, 1.2),
        fake_result("E1", 42, 2.0),
    ]
    summary = summarize_seeds(results)
    assert summary.index.tolist() == ["E2", "E1"]
    assert summary.loc["E2", "n_seeds"] == 2
    assert summary.loc["E2", "log_loss_mean"] == pytest.approx(1.1)
    assert summary.loc["E2", "log_loss_std"] == pytest.approx(
        np.std([1.0, 1.2], ddof=1)
    )
    assert summary.loc["E2", "log_loss_test_like_mean"] == pytest.approx(1.0)


def test_run_experiment_reports_baselines_calibration_and_errors(synth_factory):
    df = many_sequences(synth_factory)
    result = run_experiment(tiny_config(), df=df)
    metrics = result.metrics
    for key in ("log_loss", "log_loss_calibrated", "temperature", "best_iteration"):
        assert key in metrics
    assert result.temperature > 0
    assert {"constant_marginal", "previous_event"} <= set(result.baselines)
    assert set(result.error_analysis) == {
        "per_class_cost",
        "loss_by_position",
        "confusion",
    }
    assert result.error_analysis["confusion"].to_numpy().sum() == metrics["n"]
    assert len(result.run_id) > 0


def test_run_seeds_changes_split_and_shares_group(synth_factory):
    df = many_sequences(synth_factory)
    results = run_seeds(tiny_config(), [1, 2], df=df, group="g-test")
    assert [r.config.seed for r in results] == [1, 2]
    assert {r.config.group for r in results} == {"g-test"}
    assert len({r.run_id for r in results}) == 2


def test_final_train_predict_evaluate(synth_factory):
    train_df = many_sequences(synth_factory, n_blocks=3)
    # "Test" prefixes: other sequences truncated before their last event.
    full = many_sequences(synth_factory, n_blocks=1, length=12)
    full["sequence_id"] = "T-" + full["sequence_id"]
    last = full.groupby("sequence_id")["event_index"].transform("max")
    test_df = full[full["event_index"] < last].reset_index(drop=True)
    labels = (
        full[full["event_index"] == last][["sequence_id", "event_type"]]
        .rename(columns={"event_type": "next_event"})
        .reset_index(drop=True)
    )

    final = train_final_model(tiny_config(), train_df)
    assert final.n_trees >= 1
    assert final.model.model.tree_count_ == final.n_trees

    proba = predict_sequences(
        final.model, final.feature_config, test_df, final.temperature
    )
    assert sorted(proba.index) == sorted(labels["sequence_id"])
    assert np.allclose(proba.sum(axis=1), 1.0)

    report = evaluate_predictions(proba, labels, final.classes)
    assert report["n"] == len(labels)
    assert np.isfinite(report["log_loss"])
