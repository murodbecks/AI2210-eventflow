import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from eventflow.processing import (
    DataProcessor,
    add_expert_features,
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


def test_expert_features_use_only_current_and_previous_events(train_df):
    original = train_df.copy(deep=True)
    result = add_expert_features(train_df)

    assert pd.isna(result.loc[0, "time_since_last_event"])
    assert pd.isna(result.loc[4, "time_since_last_event"])
    assert result.loc[1, "time_since_last_event"] == 1.5
    assert result.loc[5, "time_since_last_event"] == 1.0
    assert pd.isna(result.loc[0, "previous_event_type"])
    assert result.loc[1, "previous_event_type"] == "LOAD"
    assert pd.isna(result.loc[4, "previous_event_type"])
    assert result.loc[5, "previous_event_type"] == "WARN"
    assert result.loc[2, "previous_subsystem"] == "Power"
    assert result.loc[0, "temperature_probe_gap"] == pytest.approx(0.1)
    assert result.loc[3, "vibration_probe_gap"] == pytest.approx(0.2)
    pd.testing.assert_frame_equal(train_df, original)


def test_expert_features_sort_interleaved_histories_and_restore_row_order():
    df = pd.DataFrame(
        {
            "sequence_id": ["B", "A", "B", "A"],
            "event_index": [1, 1, 0, 0],
            "timestamp": [20.0, 5.0, 10.0, 2.0],
            "event_type": ["B1", "A1", "B0", "A0"],
        },
        index=[10, 10, 11, 11],
    )

    result = add_expert_features(df)

    assert result.index.tolist() == df.index.tolist()
    assert result["sequence_id"].tolist() == df["sequence_id"].tolist()
    assert result["time_since_last_event"].tolist()[:2] == [10.0, 3.0]
    assert result["time_since_last_event"].iloc[2:].isna().all()
    assert result["previous_event_type"].tolist()[:2] == ["B0", "A0"]
    assert result["previous_event_type"].iloc[2:].isna().all()


def test_expert_features_are_optional_and_handle_missing_columns():
    df = pd.DataFrame({"value": [1.0, 2.0]})

    assert add_expert_features(df).equals(df)
    processor = DataProcessor(features="expert")
    assert list(processor.fit_transform(df).columns) == ["value"]


@pytest.mark.parametrize("imputer", ["simple", "iterative", "knn"])
def test_numerical_imputers_produce_complete_consistent_outputs(
    train_df, validation_df, imputer
):
    processor = DataProcessor(
        numerical_imputer=imputer,
        features="expert",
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
        ({"features": "bad"}, "features"),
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
