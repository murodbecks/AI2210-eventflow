"""Fast CPU tests for the autoregressive recurrent next-event models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import run_experiment
from eventflow.features import build_features
from eventflow.final import predict_sequences, train_final_model
from eventflow.forecasting import EventSynthesizer, RecursiveForecaster
from eventflow.framing import make_transitions
from eventflow.models.base import SequenceContext
from eventflow.models.sequence import (
    CATEGORICAL_COLUMNS,
    UNKNOWN_ID,
    EventTensorizer,
    RecurrentNextEvent,
)

CLASSES = ("A", "B", "C")
SMALL_FEATURES = FeatureConfig(
    feature_groups=("last_events", "streaks", "window_shares", "gaps"),
    window_sizes=(5,),
    event_classes=CLASSES,
    use_cache=False,
)
TINY = {
    "hidden_size": 8,
    "emb_dim": 4,
    "num_layers": 1,
    "device": "cpu",
    # Tiny tensors: one thread (the login node exposes hundreds of CPUs).
    "thread_count": 1,
}


def many_sequences(synth_factory, n_blocks: int = 3, length: int = 16) -> pd.DataFrame:
    blocks = []
    for b in range(n_blocks):
        block = synth_factory(seed=100 + b, n_sequences=3, length=length)
        block["sequence_id"] = f"B{b}-" + block["sequence_id"]
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def transitions(df: pd.DataFrame, ids=None, min_position: int = 0):
    """Transition rows; sequence models only use X's index."""
    X, y, _, _ = make_transitions(
        pd.DataFrame(index=df.index), df, sequence_ids=ids, min_position=min_position
    )
    return X, y


def fit_tiny(df: pd.DataFrame, **params) -> RecurrentNextEvent:
    X, y = transitions(df)
    return RecurrentNextEvent(**(TINY | {"max_epochs": 1} | params)).fit(
        X, y, history=SequenceContext(df)
    )


# --------------------------------------------------------------------------
# Tensorizer
# --------------------------------------------------------------------------


def test_tensorizer_unknown_categories_and_sensor_masks(synth_factory):
    df = synth_factory(seed=1, n_sequences=3, length=12)
    tensorizer = EventTensorizer().fit(SequenceContext(df), ["S0", "S1"])
    # S2 has a subsystem ("Motor") and device family never seen in S0/S1.
    encoded = tensorizer.transform(SequenceContext(df), ["S2"])
    subsystem = CATEGORICAL_COLUMNS.index("subsystem")
    assert (encoded.cats[:-1, subsystem] == UNKNOWN_ID).all()

    # load_reading is NaN at every t % 4 == 0; its missing flag must say so.
    s2 = df[df["sequence_id"] == "S2"].sort_values("event_index")
    n_sensors = len(tensorizer.sensor_columns)
    load = tensorizer.sensor_columns.index("load_reading")
    flags = encoded.nums[:-1, 3 + n_sensors + load]
    values = encoded.nums[:-1, 3 + load]
    expected = s2["load_reading"].isna().to_numpy()
    assert np.array_equal(flags.astype(bool), expected)
    assert np.all(values[expected] == 0.0)
    assert np.isfinite(encoded.nums).all()
    # The extra padding row is all zeros / padding ids.
    assert (encoded.cats[-1] == 0).all() and (encoded.nums[-1] == 0).all()


def test_tensorizer_stats_use_fit_sequences_only(synth_factory):
    df = synth_factory(seed=2, n_sequences=3, length=12)
    shifted = df.copy()
    shifted.loc[shifted["sequence_id"] == "S2", "temperature_reading"] += 100.0
    a = EventTensorizer().fit(SequenceContext(df), ["S0", "S1"])
    b = EventTensorizer().fit(SequenceContext(shifted), ["S0", "S1"])
    assert a.stats == b.stats


def test_tensorizer_hybrid_features_are_finite(synth_factory):
    df = synth_factory(seed=3, n_sequences=3, length=12)
    features = build_features(df, SMALL_FEATURES)
    context = SequenceContext(df, features)
    tensorizer = EventTensorizer(use_features=True).fit(context, ["S0", "S1"])
    encoded = tensorizer.transform(context, ["S0", "S1", "S2"])
    assert encoded.nums.shape[1] == tensorizer.n_numeric
    assert len(tensorizer.feature_columns) > 0
    assert "last_event_1" not in tensorizer.feature_columns  # categorical
    assert np.isfinite(encoded.nums).all()


# --------------------------------------------------------------------------
# Model contract
# --------------------------------------------------------------------------


def test_predictions_are_causal(synth_factory):
    """Changing events after t must not change the prediction at t."""
    df = synth_factory(seed=4, n_sequences=3, length=14)
    model = fit_tiny(df, max_epochs=2)
    X, _ = transitions(df)

    future = (df["sequence_id"] == "S0") & (df["event_index"] > 6)
    mutated = df.copy()
    mutated.loc[future, "event_type"] = "C"
    mutated.loc[future, "severity"] = 2
    mutated.loc[future, "temperature_reading"] = 9.0
    mutated.loc[future, "timestamp"] += 50.0

    before = model.predict_proba(X, history=SequenceContext(df))
    after = model.predict_proba(X, history=SequenceContext(mutated))
    past = X.index[(df.loc[X.index, "event_index"] <= 6).to_numpy()]
    pd.testing.assert_frame_equal(before.loc[past], after.loc[past])
    changed = X.index[future.loc[X.index].to_numpy()]
    assert not np.allclose(before.loc[changed], after.loc[changed])


def test_predict_proba_contract_and_row_order(synth_factory):
    df = synth_factory(seed=5, n_sequences=3, length=12)
    model = fit_tiny(df)
    X, _ = transitions(df)
    history = SequenceContext(df)
    proba = model.predict_proba(X, history=history)
    assert list(proba.columns) == model.classes_ == list(CLASSES)
    assert proba.index.equals(X.index)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba.to_numpy() > 0).all()

    # Any subset / order of rows gives the same values.
    subset = X.sample(frac=0.5, random_state=0)
    pd.testing.assert_frame_equal(
        model.predict_proba(subset, history=history), proba.loc[subset.index]
    )


def test_history_is_required(synth_factory):
    df = synth_factory(seed=6, n_sequences=2, length=8)
    X, y = transitions(df)
    with pytest.raises(ValueError, match="history"):
        RecurrentNextEvent(**TINY).fit(X, y)


def test_rnn_learns_a_deterministic_cycle(synth_factory):
    df = synth_factory(seed=7, n_sequences=3, length=30)
    df["event_type"] = [CLASSES[t % 3] for t in df["event_index"]]
    model = fit_tiny(df, max_epochs=40, lr=0.02, dropout=0.0, batch_size=3)
    X, y = transitions(df)
    loss = model.predict_log_loss(X, y, history=SequenceContext(df)).mean()
    assert loss < 0.3 < np.log(3)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_gated_cells_fit_and_predict(synth_factory, cell):
    df = synth_factory(seed=8, n_sequences=3, length=10)
    model = fit_tiny(df, cell=cell)
    X, _ = transitions(df)
    proba = model.predict_proba(X, history=SequenceContext(df))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_early_stopping_restores_best_epoch_and_save_load(synth_factory, tmp_path):
    df = many_sequences(synth_factory)
    ids = sorted(df["sequence_id"].unique())
    X_fit, y_fit = transitions(df, ids[:6])
    X_eval, y_eval = transitions(df, ids[6:])
    history = SequenceContext(df)
    model = RecurrentNextEvent(
        **TINY, max_epochs=12, patience=2, lr=0.05, dropout=0.0
    ).fit(X_fit, y_fit, X_eval, y_eval, history=history)

    eval_curve = [r["eval_log_loss"] for r in model.history_]
    assert model.best_iteration_ == int(np.argmin(eval_curve))
    restored = model.predict_log_loss(X_eval, y_eval, history=history).mean()
    assert restored == pytest.approx(min(eval_curve), abs=1e-4)

    path = model.save(tmp_path / "m.pt", extra={"note": "roundtrip"})
    loaded = RecurrentNextEvent.load(path, device="cpu")
    assert loaded.classes_ == model.classes_
    assert loaded.best_iteration_ == model.best_iteration_
    pd.testing.assert_frame_equal(
        loaded.predict_proba(X_eval, history=history),
        model.predict_proba(X_eval, history=history),
    )


def test_refit_params_fix_epoch_count():
    params = RecurrentNextEvent.refit_params({"max_epochs": 40, "patience": 5}, 6)
    assert params == {"max_epochs": 40, "patience": None, "n_epochs": 7}


# --------------------------------------------------------------------------
# Pipeline integration
# --------------------------------------------------------------------------


def rnn_config(**model) -> ExperimentConfig:
    return ExperimentConfig(
        name="tiny-rnn",
        features=SMALL_FEATURES,
        min_position=2,
        n_val_sequences=3,
        eval_fraction=0.34,
        model_name="rnn",
        model=TINY | {"max_epochs": 3} | model,
        use_wandb=False,
    )


@pytest.mark.parametrize("use_features", [False, True])
def test_run_experiment_with_rnn(synth_factory, use_features):
    df = many_sequences(synth_factory)
    result = run_experiment(rnn_config(use_features=use_features), df=df)
    assert np.isfinite(result.metrics["log_loss"])
    assert 0 <= result.metrics["best_iteration"] < 3
    assert result.metrics["n"] == len(result.val_y)
    assert len(result.model.history_) >= 1


def test_final_train_and_predict_with_rnn(synth_factory):
    train_df = many_sequences(synth_factory)
    test_df = many_sequences(synth_factory, n_blocks=1, length=10)
    test_df["sequence_id"] = "T-" + test_df["sequence_id"]

    final = train_final_model(rnn_config(), train_df)
    assert final.n_iterations >= 1
    assert final.model.params["n_epochs"] == final.n_iterations
    assert len(final.model.history_) == final.n_iterations

    proba = predict_sequences(final.model, final.feature_config, test_df)
    assert sorted(proba.index) == sorted(test_df["sequence_id"].unique())
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_recursive_rollout_with_rnn(synth_factory):
    df = synth_factory(seed=9, n_sequences=2, length=12)
    model = fit_tiny(df)
    prefix = df[df["event_index"] <= 8]
    actual = df[df["event_index"] > 8][
        ["sequence_id", "event_index", "timestamp", "event_type"]
    ].reset_index(drop=True)
    forecaster = RecursiveForecaster(
        model, SMALL_FEATURES, EventSynthesizer.from_train_df(df, seed=0)
    )
    result = forecaster.rollout(prefix, horizon=3, n_samples=2, actual=actual, seed=0)
    assert len(result["paths"]) == 2 * 2 * 3
    assert all(np.isfinite(v) for v in result["per_horizon_ll"])


def test_build_configs_uses_model_family_defaults(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_experiments import build_configs

    spec = {
        "defaults": {"model_name": "catboost", "use_wandb": False},
        "model_defaults": {
            "catboost": {"iterations": 3000, "depth": 6},
            "rnn": {"hidden_size": 128, "max_epochs": 40},
        },
        "experiments": {
            "cb": {"model": {"depth": 8}},
            "rnn": {"model_name": "rnn"},
            "gru": {"model_name": "gru", "model": {"hidden_size": 64}},
        },
    }
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(spec))
    configs = build_configs(path, smoke=False, no_wandb=True)
    assert configs["cb"].model == {"iterations": 3000, "depth": 8}
    assert configs["rnn"].model == {"hidden_size": 128, "max_epochs": 40}
    assert configs["gru"].model == {"hidden_size": 64, "max_epochs": 40}

    smoke = build_configs(path, smoke=True, no_wandb=True)
    assert smoke["rnn"].model["max_epochs"] == 2
    assert "max_epochs" not in smoke["cb"].model
