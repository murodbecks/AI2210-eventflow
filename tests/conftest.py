import numpy as np
import pandas as pd
import pytest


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
