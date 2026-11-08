from pathlib import Path

import pandas as pd
import pytest

DATA_DIR = Path(__file__).parents[1] / "data"
TRAIN_PATH = DATA_DIR / "eventflow_train.csv"
TEST_PATH = DATA_DIR / "eventflow_test.csv"

EXPECTED_COLUMNS = [
    "sequence_id",
    "event_index",
    "timestamp",
    "event_type",
    "subsystem",
    "severity",
    "shift_code",
    "operator_group",
    "device_family",
    "firmware_channel",
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_3",
    "telemetry_ch_4",
    "telemetry_ch_2",
]
CATEGORICAL_COLUMNS = [
    "sequence_id",
    "event_type",
    "subsystem",
    "operator_group",
    "device_family",
    "firmware_channel",
]
SENSOR_COLUMNS_WITH_MISSINGNESS = [
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_3",
    "telemetry_ch_4",
    "telemetry_ch_2",
]

pytestmark = pytest.mark.data


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        pytest.skip(f"Dataset is not downloaded: {path}")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def train_data() -> pd.DataFrame:
    return _load_csv(TRAIN_PATH)


@pytest.fixture(scope="module")
def test_data() -> pd.DataFrame:
    return _load_csv(TEST_PATH)


@pytest.mark.parametrize(
    ("fixture_name", "expected_rows", "expected_sequences"),
    [
        ("train_data", 1_203_963, 6_500),
        ("test_data", 138_828, 900),
    ],
)
def test_dataset_shape_columns_and_sequence_count(
    request, fixture_name, expected_rows, expected_sequences
):
    data = request.getfixturevalue(fixture_name)

    assert data.shape == (expected_rows, len(EXPECTED_COLUMNS))
    assert list(data.columns) == EXPECTED_COLUMNS
    assert data["sequence_id"].nunique() == expected_sequences


@pytest.mark.parametrize("fixture_name", ["train_data", "test_data"])
def test_event_records_have_expected_types(request, fixture_name):
    data = request.getfixturevalue(fixture_name)

    for column in CATEGORICAL_COLUMNS:
        assert pd.api.types.is_string_dtype(data[column].dtype)
    for column in set(EXPECTED_COLUMNS) - set(CATEGORICAL_COLUMNS):
        assert pd.api.types.is_numeric_dtype(data[column].dtype)


@pytest.mark.parametrize("fixture_name", ["train_data", "test_data"])
def test_sequences_are_chronological_with_contiguous_indices(request, fixture_name):
    data = request.getfixturevalue(fixture_name)
    grouped = data.groupby("sequence_id", sort=False)

    assert not data.duplicated(["sequence_id", "event_index"]).any()
    assert grouped["event_index"].min().eq(0).all()
    assert grouped["event_index"].max().add(1).eq(grouped.size()).all()
    assert grouped["event_index"].diff().dropna().eq(1).all()
    assert grouped["timestamp"].diff().dropna().ge(0).all()
    assert grouped.size().between(90, 250).all()


def test_train_and_test_sequences_are_disjoint(train_data, test_data):
    assert set(train_data["sequence_id"]).isdisjoint(test_data["sequence_id"])


def test_event_classes_are_consistent(train_data, test_data):
    train_events = set(train_data["event_type"])

    assert len(train_events) == 14
    assert set(test_data["event_type"]) <= train_events


@pytest.mark.parametrize("fixture_name", ["train_data", "test_data"])
def test_required_fields_and_sensor_missingness(request, fixture_name):
    data = request.getfixturevalue(fixture_name)

    required = ["sequence_id", "event_index", "timestamp", "event_type", "subsystem"]
    assert not data[required].isna().any().any()
    assert data[SENSOR_COLUMNS_WITH_MISSINGNESS].isna().any().all()
