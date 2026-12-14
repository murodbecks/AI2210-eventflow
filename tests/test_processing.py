import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from eventflow.processing import (
    HISTORY_GROUPS,
    DataProcessor,
    SensorCleaner,
    add_history_features,
    build_inputs,
    embedding_processor,
    get_categorical_column_names,
    get_numeric_column_names,
)


def test_column_detection_by_dtype():
    df = pd.DataFrame(
        {
            "integer": [1, 2],
            "floating": [1.0, 2.0],
            "boolean": [True, False],
            "string": ["a", "b"],
            "object": pd.Series(["a", "b"], dtype=object),
            "category": pd.Series(["a", "b"], dtype="category"),
        }
    )

    assert get_numeric_column_names(df) == ["integer", "floating"]
    assert set(get_categorical_column_names(df)) == {
        "boolean",
        "string",
        "object",
        "category",
    }


def _history_df() -> pd.DataFrame:
    """Two shuffled sequences: A A B A (gaps 1, 2, 3) and B C (gap 4)."""
    return pd.DataFrame(
        {
            "sequence_id": ["S0", "S0", "S1", "S0", "S0", "S1"],
            "event_index": [0, 1, 0, 2, 3, 1],
            "timestamp": [0.0, 1.0, 10.0, 3.0, 6.0, 14.0],
            "event_type": ["A", "A", "B", "B", "A", "C"],
            "load_reading": [np.nan, 1.0, 2.0, 3.0, 5.0, 4.0],
        }
    )


class TestAddHistoryFeatures:
    def test_hand_computed_values(self):
        result = add_history_features(
            _history_df(),
            groups=("window_shares", "streaks", "rows_since"),
            window_sizes=(2,),
        )
        s0 = result[result["sequence_id"] == "S0"]
        # S0 = A A B A: shares of A over the last 2 events.
        assert np.allclose(s0["share_A_w2"], [1.0, 1.0, 0.5, 0.5])
        assert np.allclose(s0["share_B_w2"], [0.0, 0.0, 0.5, 0.5])
        assert np.allclose(s0["share_C_w2"], [0.0, 0.0, 0.0, 0.0])
        assert s0["event_streak_len"].tolist() == [1, 2, 1, 1]
        assert np.allclose(s0["rows_since_A"], [0.0, 0.0, 1.0, 0.0])
        assert s0["rows_since_B"].isna().tolist() == [True, True, False, False]
        assert np.allclose(s0["rows_since_B"].iloc[2:], [0.0, 1.0])

    def test_time_and_expanding_groups(self):
        result = add_history_features(
            _history_df(),
            groups=("time_since", "gaps", "expanding"),
            window_sizes=(3,),
        )
        s0 = result[result["sequence_id"] == "S0"]
        # time since the *previous* A (current row excluded): NaN, 1, 2, 5
        assert s0["time_since_A"].isna().tolist() == [True, False, False, False]
        assert np.allclose(s0["time_since_A"].iloc[1:], [1.0, 2.0, 5.0])
        assert np.allclose(s0["dt_last"].fillna(0), [0.0, 1.0, 2.0, 3.0])
        assert np.allclose(s0["log_dt_last"].fillna(0), np.log1p([0.0, 1.0, 2.0, 3.0]))
        assert np.allclose(s0["dt_mean_w3"].fillna(0), [0.0, 1.0, 1.5, 2.0])
        assert np.allclose(s0["time_since_start"], [0.0, 1.0, 3.0, 6.0])
        assert s0["position"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert np.allclose(s0["exp_share_A"], [1.0, 1.0, 2 / 3, 0.75])

    def test_sensor_group_uses_available_readings(self):
        result = add_history_features(
            _history_df(), groups=("sensors",), window_sizes=(2,)
        )
        s0 = result[result["sequence_id"] == "S0"]
        # mean over *available* readings: an all-NaN window stays NaN
        assert np.allclose(
            s0["load_reading_mean_w2"], [np.nan, 1.0, 2.0, 4.0], equal_nan=True
        )
        assert np.allclose(s0["n_real_w2"], [0.0, 1.0, 2.0, 2.0])
        assert "temperature_probe_gap" not in result  # probes absent -> no gap

    def test_row_order_and_index_preserved_and_causal(self):
        df = _history_df()  # already shuffled
        original = df.copy(deep=True)
        groups = (
            "window_shares",
            "streaks",
            "time_since",
            "rows_since",
            "gaps",
            "expanding",
            "sensors",
        )
        before = add_history_features(df, groups=groups)

        assert before.index.equals(df.index)
        assert before["sequence_id"].tolist() == df["sequence_id"].tolist()
        pd.testing.assert_frame_equal(df, original)

        # Mutate S0's future (event_index >= 2) and all of S1: rows 0-1 of S0
        # must not move.
        mutated = df.copy()
        future = (mutated["sequence_id"] == "S0") & (mutated["event_index"] >= 2)
        mutated.loc[future, "event_type"] = "Z"
        mutated.loc[mutated["sequence_id"] == "S1", "event_type"] = "Z"
        mutated.loc[mutated["sequence_id"] == "S1", "timestamp"] += 100.0
        after = add_history_features(mutated, groups=groups, classes=["A", "B", "C"])
        past = ((df["sequence_id"] == "S0") & (df["event_index"] < 2)).to_numpy()
        pd.testing.assert_frame_equal(before[past], after[past])

    def test_class_vocabulary_is_pinned(self):
        df = _history_df()
        pinned = add_history_features(
            df, groups=("window_shares",), classes=["A", "B", "C", "NEVER"]
        )
        assert [c for c in pinned.columns if c.startswith("share_")] == [
            "share_A_w10",
            "share_B_w10",
            "share_C_w10",
            "share_NEVER_w10",
            "share_A_w20",
            "share_B_w20",
            "share_C_w20",
            "share_NEVER_w20",
            "share_A_w50",
            "share_B_w50",
            "share_C_w50",
            "share_NEVER_w50",
        ]
        assert (pinned["share_NEVER_w10"] == 0).all()

    def test_group_selection(self):
        df = _history_df()
        assert add_history_features(df, groups=()).equals(df)
        only_streaks = add_history_features(df, groups=("streaks",))
        assert only_streaks.columns.tolist() == [*df.columns, "event_streak_len"]
        assert list(HISTORY_GROUPS)  # the public registry
        with pytest.raises(ValueError, match="Unknown history feature groups"):
            add_history_features(df, groups=("nope",))

    def test_frame_without_sequence_columns_is_untouched(self):
        df = pd.DataFrame({"value": [1.0, 2.0]})
        assert add_history_features(df).equals(df)


@pytest.mark.parametrize("imputer", ["simple", "iterative", "knn"])
def test_numerical_imputers_produce_complete_consistent_outputs(
    train_df, validation_df, imputer
):
    processor = DataProcessor(
        numerical_imputer=imputer,
        drop_columns=["sequence_id"],
    )

    train_output = processor.fit_transform(train_df)
    validation_output = processor.transform(validation_df)

    assert not train_output.isna().any().any()
    assert not validation_output.isna().any().any()
    assert list(train_output.columns) == list(validation_output.columns)
    assert list(processor.get_feature_names_out()) == list(train_output.columns)
    assert not any(column.startswith("sequence_id") for column in train_output)
    assert list(validation_output.index) == list(validation_df.index)


def test_none_imputer_preserves_numerical_missing_values(train_df):
    output = DataProcessor(
        numerical_imputer="none",
        categorical_imputer="none",
        categorical_encoder="none",
        drop_columns=["sequence_id"],
    ).fit_transform(train_df)

    assert output["sensor"].isna().sum() == 1
    assert output["category"].isna().sum() == 1


def test_nullable_pandas_dtypes_are_normalized():
    df = pd.DataFrame(
        {
            "integer": pd.Series([1, pd.NA], dtype="Int64"),
            "string": pd.Series(["a", pd.NA], dtype="string"),
            "boolean": pd.Series([True, pd.NA], dtype="boolean"),
            "category": pd.Series(["x", pd.NA], dtype="category"),
        }
    )
    processor = DataProcessor(
        categorical_imputer="constant", categorical_encoder="none"
    )

    output = processor.fit_transform(df)

    assert output.loc[1, "integer"] == 1
    assert output.loc[1, ["string", "boolean", "category"]].eq("__MISSING__").all()
    assert not output.isna().any().any()


def test_imputer_uses_training_statistics_only(train_df, validation_df):
    processor = DataProcessor(drop_columns=["sequence_id"])
    processor.fit(train_df)
    output = processor.transform(validation_df)

    assert output.loc[11, "sensor"] == 20.0


def test_imputer_kwargs_override_defaults(train_df, validation_df):
    processor = DataProcessor(
        imputer_kwargs={"strategy": "mean"}, drop_columns=["sequence_id"]
    )
    processor.fit(train_df)
    output = processor.transform(validation_df)

    expected = train_df["sensor"].mean()
    assert output.loc[11, "sensor"] == pytest.approx(expected)


def test_missing_indicators_are_created_from_training_missingness(
    train_df, validation_df
):
    processor = DataProcessor(add_missing_indicators=True, drop_columns=["sequence_id"])
    train_output = processor.fit_transform(train_df)
    validation_output = processor.transform(validation_df)

    assert "is_sensor_missing" in train_output
    assert "is_complete_missing" not in train_output
    assert train_output["is_sensor_missing"].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]
    assert validation_output["is_sensor_missing"].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("scaler", ["standard", "minmax", "robust"])
def test_scalers_are_fitted_on_training_data(train_df, validation_df, scaler):
    processor = DataProcessor(
        numerical_imputer="simple", scaler=scaler, drop_columns=["sequence_id"]
    )
    output = processor.fit_transform(train_df)
    validation_output = processor.transform(validation_df)
    train_sensor = train_df["sensor"].fillna(train_df["sensor"].median())

    if scaler == "standard":
        assert output["sensor"].mean() == pytest.approx(0.0, abs=1e-12)
        assert output["sensor"].std(ddof=0) == pytest.approx(1.0)
        expected = (100.0 - train_sensor.mean()) / train_sensor.std(ddof=0)
    elif scaler == "minmax":
        assert output["sensor"].min() == pytest.approx(0.0)
        assert output["sensor"].max() == pytest.approx(1.0)
        expected = (100.0 - train_sensor.min()) / (
            train_sensor.max() - train_sensor.min()
        )
    else:
        assert output["sensor"].median() == pytest.approx(0.0)
        lower, upper = np.percentile(train_sensor, [25, 75])
        expected = (100.0 - train_sensor.median()) / (upper - lower)

    assert validation_output.loc[10, "sensor"] == pytest.approx(expected)


def test_no_scaling_preserves_complete_numerical_column(train_df):
    output = DataProcessor(drop_columns=["sequence_id"]).fit_transform(train_df)

    np.testing.assert_allclose(output["complete"], train_df["complete"])


def test_one_hot_encoding_handles_unknown_and_missing_categories(
    train_df, validation_df
):
    processor = DataProcessor(
        categorical_imputer="constant", drop_columns=["sequence_id"]
    )
    processor.fit(train_df)
    output = processor.transform(validation_df)

    assert "category_green" not in output
    assert output.loc[10, ["category_red", "category_blue"]].sum() == 0
    assert output.loc[11, "category___MISSING__"] == 1
    assert "blank_category_G3" not in output


def test_ordinal_encoding_marks_unknown_categories(train_df, validation_df):
    processor = DataProcessor(
        categorical_encoder="ordinal", drop_columns=["sequence_id"]
    )
    processor.fit(train_df)
    output = processor.transform(validation_df)

    assert output.loc[10, "category"] == -1
    assert output["category"].dtype != object


def test_unencoded_categorical_imputation(train_df):
    most_frequent = DataProcessor(
        categorical_encoder="none", drop_columns=["sequence_id"]
    ).fit_transform(train_df)
    constant = DataProcessor(
        categorical_imputer="constant",
        categorical_encoder="none",
        drop_columns=["sequence_id"],
    ).fit_transform(train_df)

    assert most_frequent.loc[1, "category"] == "red"
    assert most_frequent.loc[1, "blank_category"] == "G1"
    assert constant.loc[1, "category"] == "__MISSING__"
    assert constant.loc[1, "subsystem"] == "Power"
    assert pd.api.types.is_string_dtype(most_frequent["category"].dtype)
    assert not pd.api.types.is_numeric_dtype(most_frequent["category"].dtype)


def test_explicit_column_selection_supports_numeric_categorical_fields(train_df):
    processor = DataProcessor(
        numeric_columns=["sensor"],
        categorical_columns=["severity"],
        categorical_encoder="none",
    )
    output = processor.fit_transform(train_df)

    assert list(output.columns) == ["sensor", "severity"]
    assert output["severity"].dtype != object
    assert processor.numeric_columns_ == ["sensor"]
    assert processor.categorical_columns_ == ["severity"]


def test_explicit_categorical_columns_are_excluded_from_numeric_inference(train_df):
    processor = DataProcessor(
        categorical_columns=["severity"], drop_columns=["sequence_id"]
    )
    processor.fit(train_df)

    assert "severity" not in processor.numeric_columns_
    assert "severity" in processor.categorical_columns_


def test_training_empty_columns_are_dropped_consistently(train_df, validation_df):
    processor = DataProcessor(drop_columns=["sequence_id"])
    train_output = processor.fit_transform(train_df)
    validation_output = processor.transform(validation_df)

    assert "all_empty" in processor.empty_columns_
    assert not any(column.startswith("all_empty") for column in train_output)
    assert not any(column.startswith("all_empty") for column in validation_output)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"drop_columns": ["unknown"]}, "drop_columns"),
        ({"numeric_columns": ["unknown"]}, "selected columns"),
        ({"numeric_columns": ["sensor"], "categorical_columns": ["sensor"]}, "both"),
        ({"numerical_imputer": "bad"}, "numerical imputer"),
        ({"scaler": "bad"}, "scaler"),
        ({"categorical_imputer": "bad"}, "categorical imputer"),
        ({"categorical_encoder": "bad"}, "categorical encoder"),
    ],
)
def test_invalid_configuration_raises_clear_errors(train_df, kwargs, match):
    with pytest.raises(ValueError, match=match):
        DataProcessor(**kwargs).fit(train_df)


def test_transform_validates_fitting_and_required_columns(train_df):
    processor = DataProcessor()
    with pytest.raises(NotFittedError):
        processor.transform(train_df)

    processor.fit(train_df)
    with pytest.raises(ValueError, match="missing fitted feature columns"):
        processor.transform(train_df.drop(columns=["sensor"]))


class TestBuildInputs:
    """``build_inputs`` is the one input frame every model consumes."""

    def test_raw_replaces_the_timestamp_by_the_gap(self):
        frame = build_inputs(_history_df(), ("raw",))
        s0 = frame[frame["sequence_id"] == "S0"]
        assert {"position", "log_gap", "event_type", "load_reading"} <= set(frame)
        assert {"sequence_id", "event_index"} <= set(frame)  # layout columns
        assert not {"timestamp", "subsystem"} & set(frame)
        assert s0["position"].tolist() == [0, 1, 2, 3]
        assert np.allclose(s0["log_gap"], np.log1p([0.0, 1.0, 2.0, 3.0]))
        assert "event_type" in get_categorical_column_names(frame)
        assert embedding_processor().get_params()["categorical_encoder"] == "ordinal"

    def test_lags(self):
        frame = build_inputs(_history_df(), ("lags",), n_lags=2)
        s0 = frame[frame["sequence_id"] == "S0"]
        assert s0["event_lag_0"].tolist() == ["A", "A", "B", "A"]
        assert s0["event_lag_1"].tolist() == ["START", "A", "A", "B"]
        assert "position" not in frame and "load_reading" not in frame  # raw not asked

    def test_history_groups(self):
        frame = build_inputs(_history_df(), ("history",), window_sizes=(2,))
        assert {"share_A_w2", "event_streak_len", "dt_last", "position"} <= set(frame)
        only_gaps = build_inputs(_history_df(), ("raw", "gaps"), window_sizes=(2,))
        assert "dt_last" in only_gaps and "share_A_w2" not in only_gaps
        with pytest.raises(ValueError, match="Unknown inputs"):
            build_inputs(_history_df(), ("raw", "nope"))

    def test_history_shorthand_skips_sensors_only_without_sensor_columns(self):
        no_sensors = _history_df().drop(columns=["load_reading"])
        frame = build_inputs(no_sensors, ("history",), window_sizes=(2,))
        assert "share_A_w2" in frame and "n_real_w2" not in frame
        assert "n_real_w2" in build_inputs(
            _history_df(), ("history",), window_sizes=(2,)
        )
        with pytest.raises(ValueError, match="no sensor columns"):
            build_inputs(no_sensors, ("sensors",))

    def test_row_order_preserved_and_causal(self):
        df = _history_df()  # shuffled rows
        options = {"n_lags": 2, "window_sizes": (2,)}
        before = build_inputs(df, ("raw", "lags", "history"), **options)
        assert before["sequence_id"].tolist() == df["sequence_id"].tolist()

        future = (df["sequence_id"] == "S0") & (df["event_index"] >= 2)
        mutated = df.copy()
        mutated.loc[future, "event_type"] = "Z"
        mutated.loc[future, "load_reading"] = 99.0
        after = build_inputs(
            mutated, ("raw", "lags", "history"), classes=["A", "B", "C"], **options
        )
        past = ((df["sequence_id"] == "S0") & (df["event_index"] < 2)).to_numpy()
        pd.testing.assert_frame_equal(before[past], after[past])


def _smooth_sensor_df(n_sequences=3, length=30, noise=0.05, seed=0):
    """Two stationary noisy sensors, shuffled rows; ``load_reading`` has a blank."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sequences):
        for t in range(length):
            rows.append(
                {
                    "sequence_id": f"S{s}",
                    "event_index": t,
                    "load_reading": 0.5 + rng.normal(0, noise),
                    "temperature_reading": 1.0 + rng.normal(0, noise),
                }
            )
    df = pd.DataFrame(rows)
    df.loc[(df.sequence_id == "S0") & (df.event_index == 5), "load_reading"] = np.nan
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _at(df, sequence, t):
    return df[(df.sequence_id == sequence) & (df.event_index == t)].iloc[0]


class TestSensorCleaner:
    def _with_spike(self):
        df = _smooth_sensor_df()
        row = (df.sequence_id == "S1") & (df.event_index == 12)
        df.loc[row, "load_reading"] = 50.0
        return df

    @pytest.mark.parametrize("spike_fill", ["median", "last", "ewma"])
    def test_replaces_only_spikes_and_flags_them(self, spike_fill):
        df = self._with_spike()
        out = SensorCleaner(spike_k=5, spike_fill=spike_fill).fit(df).transform(df)
        assert out.index.equals(df.index)  # input row order restored
        spike = _at(out, "S1", 12)
        assert spike["was_spike_load_reading"] == 1.0
        assert spike["load_reading"] < 2  # no longer the planted 50
        if spike_fill == "last":
            assert spike["load_reading"] == _at(df, "S1", 11)["load_reading"]
        # a reading that was already missing stays missing and unflagged
        blank = _at(out, "S0", 5)
        assert np.isnan(blank["load_reading"])
        assert blank["was_spike_load_reading"] == 0.0
        assert out["was_spike_load_reading"].sum() == 1
        assert out["was_spike_temperature_reading"].sum() == 0

    def test_decisions_use_only_past_readings(self):
        df = self._with_spike()
        cleaner = SensorCleaner(spike_k=5, spike_fill="ewma", fill="ewma").fit(df)
        future = df.copy()
        future.loc[future.event_index > 12, "load_reading"] = 1000.0
        a, b = cleaner.transform(df), cleaner.transform(future)
        early = df.event_index <= 12
        pd.testing.assert_frame_equal(a[early], b[early])

    def test_thresholds_come_from_fit_rows_only(self):
        calm, noisy = _smooth_sensor_df(noise=0.001), _smooth_sensor_df(noise=0.5)
        flagged = SensorCleaner(spike_k=5).fit(calm).transform(noisy)
        own = SensorCleaner(spike_k=5).fit(noisy).transform(noisy)
        assert flagged["was_spike_load_reading"].sum() > 0
        assert (
            own["was_spike_load_reading"].sum()
            < flagged["was_spike_load_reading"].sum()
        )

    def test_clip_caps_at_training_quantiles_and_keeps_blanks(self):
        df = self._with_spike()
        out = SensorCleaner(clip=0.05).fit(df).transform(df)
        assert out["load_reading"].max() < 50
        assert np.isnan(_at(out, "S0", 5)["load_reading"])
        assert not any(c.startswith("was_") for c in out)

    def test_fill_last_uses_the_previous_reading_of_the_same_sequence(self):
        df = _smooth_sensor_df()
        cleaner = SensorCleaner(fill="last").fit(df)
        out = cleaner.transform(df)
        assert out.index.equals(df.index)
        filled = _at(out, "S0", 5)
        assert filled["load_reading"] == _at(df, "S0", 4)["load_reading"]
        assert filled["was_blank_load_reading"] == 1.0
        assert out["was_blank_load_reading"].sum() == 1
        assert set(cleaner.flag_columns) == {
            "was_blank_load_reading",
            "was_blank_temperature_reading",
        }

    def test_off_is_a_no_op(self):
        df = self._with_spike()
        assert SensorCleaner().fit(df).transform(df) is df

    def test_rejects_unknown_fill(self):
        with pytest.raises(ValueError):
            SensorCleaner(fill="mean")
