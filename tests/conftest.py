import numpy as np
import pandas as pd
import pytest

SYNTHETIC_CLASSES = ("A", "B", "C")


def make_event_df(
    seed: int = 0, n_sequences: int = 3, length: int = 12
) -> pd.DataFrame:
    """Small synthetic EventFlow-like frame with shuffled row order."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sequences):
        for t in range(length):
            rows.append(
                {
                    "sequence_id": f"S{s}",
                    "event_index": t,
                    "timestamp": 0.5 * (t + 1) + rng.uniform(0, 0.1),
                    "event_type": SYNTHETIC_CLASSES[
                        rng.integers(0, len(SYNTHETIC_CLASSES))
                    ],
                    "subsystem": ["Power", "Cooling", "Motor"][s % 3],
                    "severity": int(rng.integers(0, 3)),
                    "shift_code": int(t % 2),
                    "operator_group": f"G{t % 2}",
                    "device_family": f"F{s}",
                    "firmware_channel": "FW1",
                    "load_reading": rng.uniform(0, 1) if t % 4 else np.nan,
                    "temperature_reading": rng.uniform(0, 1),
                    "temp_probe_b": rng.uniform(0, 1),
                    "vibration_reading": rng.uniform(0, 1),
                    "vibration_probe_b": rng.uniform(0, 1),
                    "pressure_reading": rng.uniform(0, 1),
                    "power_draw": rng.uniform(0, 1),
                    "coolant_flow": rng.uniform(0, 1),
                    "control_signal": rng.uniform(0, 1),
                    "ambient_index": rng.uniform(-1, 1),
                    "efficiency_estimate": rng.uniform(0, 1),
                    "acoustic_level": rng.uniform(0, 1),
                    "telemetry_ch_1": rng.uniform(-1, 1),
                    "telemetry_ch_2": rng.uniform(-1, 1),
                    "telemetry_ch_3": rng.uniform(-1, 1),
                    "telemetry_ch_4": rng.uniform(-1, 1),
                }
            )
    df = pd.DataFrame(rows)
    # Shuffled row order: feature builders must restore order internally.
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.fixture
def synth_factory():
    """Factory fixture for synthetic event frames with custom seeds/sizes."""
    return make_event_df


@pytest.fixture
def event_df() -> pd.DataFrame:
    return make_event_df()


@pytest.fixture
def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": ["A"] * 4 + ["B"] * 4,
            "event_index": list(range(4)) * 2,
            "timestamp": [1.0, 2.5, 4.0, 7.0, 2.0, 3.0, 3.5, 6.0],
            "event_type": [
                "LOAD",
                "WARN",
                "COOL",
                "LOAD",
                "WARN",
                "COOL",
                "WARN",
                "STOP",
            ],
            "subsystem": [
                "Power",
                "Power",
                "Cooling",
                "Power",
                None,
                "Cooling",
                "Motor",
                "General",
            ],
            "severity": [0, 1, 2, 0, 1, 2, 3, 0],
            "sensor": [1.0, np.nan, 2.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            "complete": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "temperature_reading": [0.5, np.nan, 0.7, 0.8, 0.4, 0.6, 0.9, 0.3],
            "temp_probe_b": [0.4, 0.6, 0.5, 0.9, 0.2, 0.8, 0.7, 0.5],
            "vibration_reading": [0.1, 0.2, 0.4, 0.3, 0.5, 0.4, 0.2, 0.1],
            "vibration_probe_b": [0.2, 0.1, 0.2, 0.5, 0.3, 0.6, 0.4, 0.3],
            "category": ["red", None, "blue", "red", "blue", "red", "blue", "red"],
            "blank_category": ["G1", " ", "G2", "G1", "G2", "G1", "G2", "G1"],
            "all_empty": [np.nan] * 8,
        }
    )


@pytest.fixture
def validation_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": ["C", "C", "D", "D"],
            "event_index": [0, 1, 0, 1],
            "timestamp": [10.0, 12.0, 1.0, 1.25],
            "event_type": ["WARN", "NEW_EVENT", "COOL", "LOAD"],
            "subsystem": ["NewSubsystem", None, "Motor", "Power"],
            "severity": [1, 2, 0, 3],
            "sensor": [100.0, np.nan, 40.0, 50.0],
            "complete": [np.nan, 200.0, 300.0, 400.0],
            "temperature_reading": [1.0, 0.2, 0.5, 0.7],
            "temp_probe_b": [0.8, 0.4, 0.4, 0.9],
            "vibration_reading": [0.2, 0.3, 0.5, 0.4],
            "vibration_probe_b": [0.1, 0.5, 0.4, 0.4],
            "category": ["green", None, "red", "blue"],
            "blank_category": ["G3", "", "G1", "G2"],
            "all_empty": [1.0, 2.0, 3.0, 4.0],
        },
        index=[10, 11, 12, 13],
    )
