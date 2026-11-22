"""Causal, group-based feature building for next-event prediction.

Every feature at row ``t`` is computed from events ``0..t`` of the same
sequence only — row ``t``'s features are meant to predict ``event_type[t+1]``.
This is guaranteed structurally (groupby + shift/cumsum/ffill, never a
negative shift) and guarded by the future-mutation causality test in
``tests/test_features.py``.

Design invariants
-----------------
- **One implementation for training and rollout.** The recursive forecaster
  calls the same :func:`build_features` on extended histories and keeps the
  last row, so there is no train/serve skew.
- **Fixed class vocabulary.** Per-class columns (window shares,
  time-since-last) are built for ``FeatureConfig.event_classes`` when given,
  so training frames and rollout frames always have identical columns.
- **Sensor groups degrade gracefully on synthetic rows.** Recursive rollout
  appends events without measurements; rolling sensor statistics are computed
  over *available* values in the window and a ``n_real_w{W}`` count tells the
  model how much of the window is real.
- **No sequence-total-length features.** Features like
  ``position / len(sequence)`` are computable on training sequences but
  semantically wrong on test prefixes (every test prediction row would be
  1.0), so they are deliberately avoided.
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eventflow.config import FeatureConfig

SENSOR_COLUMNS: tuple[str, ...] = (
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
    "telemetry_ch_2",
    "telemetry_ch_3",
    "telemetry_ch_4",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "sequence_id",
    "event_index",
    "timestamp",
    "event_type",
)


@dataclass(frozen=True)
class FeatureGroup:
    """A named, optional feature builder with sensor-dependency metadata."""

    name: str
    requires_sensors: bool
    builder: Callable[[pd.DataFrame, FeatureConfig], pd.DataFrame]


def _resolve_classes(df: pd.DataFrame, config: FeatureConfig) -> list[str]:
    classes = config.event_classes
    if classes is None:
        return sorted(df["event_type"].dropna().unique().tolist())
    unknown = set(df["event_type"].dropna().unique()) - set(classes)
    if unknown:
        raise ValueError(
            f"Data contains event classes not in FeatureConfig.event_classes: {sorted(unknown)}"
        )
    return list(classes)


def _build_last_events(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    out = {}
    grouped = sdf.groupby("sequence_id", sort=False)
    for k in range(1, config.last_k + 1):
        out[f"last_event_{k}"] = grouped["event_type"].shift(k - 1)
        if "subsystem" in sdf.columns:
            out[f"last_subsystem_{k}"] = grouped["subsystem"].shift(k - 1)
    return pd.DataFrame(out, index=sdf.index)


def _streak_lengths(sdf: pd.DataFrame, column: str) -> pd.Series:
    """Run length of consecutive equal values ending at (and including) each row."""
    value = sdf[column]
    first = sdf.groupby("sequence_id", sort=False).cumcount().eq(0)
    changed = value.ne(value.shift()) | first
    block_id = changed.groupby(sdf["sequence_id"]).cumsum()
    return sdf.groupby(["sequence_id", block_id], sort=False).cumcount() + 1


def _build_streaks(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    out = {"event_streak_len": _streak_lengths(sdf, "event_type")}
    if "subsystem" in sdf.columns:
        out["subsystem_streak_len"] = _streak_lengths(sdf, "subsystem")
    return pd.DataFrame(out, index=sdf.index)


def _build_window_shares(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    classes = _resolve_classes(sdf, config)
    one_hot = pd.DataFrame(
        np.stack(
            [sdf["event_type"].to_numpy() == cls for cls in classes], axis=1
        ).astype(float),
        columns=classes,
        index=sdf.index,
    )
    groups = one_hot.groupby(sdf["sequence_id"], sort=False)
    cumulative = groups.cumsum()
    # Position within each sequence (1-based) is the denominator's upper bound.
    seq_position = sdf.groupby("sequence_id", sort=False).cumcount() + 1

    out = {}
    for window in config.window_sizes:
        # Shift the running COUNT (not the 0/1 flag) back by `window` rows.
        in_window = cumulative - cumulative.groupby(
            sdf["sequence_id"], sort=False
        ).shift(window).fillna(0.0)
        seen = np.minimum(seq_position, window).astype(float)
        for cls in classes:
            out[f"share_{cls}_w{window}"] = in_window[cls] / seen
    return pd.DataFrame(out, index=sdf.index)


def _build_time_since_last(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Time since each class last occurred *strictly before* the current event.

    Excluding the current row keeps this a periodicity/hazard signal: when the
    current event is of class ``c`` itself, the feature reports the gap since
    the *previous* ``c`` (the observed inter-arrival time), not a constant 0.
    """
    classes = _resolve_classes(sdf, config)
    out = {}
    timestamp = sdf["timestamp"]
    for cls in classes:
        occurred = timestamp.where(sdf["event_type"].eq(cls))
        last_seen = occurred.groupby(sdf["sequence_id"], sort=False).ffill()
        previous_seen = last_seen.groupby(sdf["sequence_id"], sort=False).shift(1)
        out[f"time_since_{cls}"] = timestamp - previous_seen
    return pd.DataFrame(out, index=sdf.index)


def _build_rows_since_last(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Number of *rows* since each event class last occurred (0 = this row).

    Complements ``time_since_last`` (which is in time units): counting events
    instead of time exposes event-count periodicity (e.g. scheduled
    MAINTENANCE_CHECK about every 25-35 events) and phase length. NaN when the
    class has not occurred yet in the sequence. Causal: only rows <= t.
    """
    classes = _resolve_classes(sdf, config)
    row_no = sdf.groupby("sequence_id", sort=False).cumcount()
    out = {}
    for cls in classes:
        last_row = row_no.where(sdf["event_type"].eq(cls))
        last_row = last_row.groupby(sdf["sequence_id"], sort=False).ffill()
        out[f"rows_since_{cls}"] = row_no - last_row
    return pd.DataFrame(out, index=sdf.index)


def _build_gaps(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    grouped = sdf.groupby("sequence_id", sort=False)
    dt = grouped["timestamp"].diff()
    out = {
        "log_dt_last": np.log1p(dt.clip(lower=0)),
        "dt_last": dt,
    }
    for window in config.window_sizes:
        rolled = dt.groupby(sdf["sequence_id"], sort=False).rolling(
            window, min_periods=1
        )
        out[f"dt_mean_w{window}"] = rolled.mean().reset_index(level=0, drop=True)
        out[f"dt_max_w{window}"] = rolled.max().reset_index(level=0, drop=True)
    first_ts = grouped["timestamp"].transform("first")
    out["time_since_start"] = sdf["timestamp"] - first_ts
    return pd.DataFrame(out, index=sdf.index)


def _build_expanding(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    classes = _resolve_classes(sdf, config)
    one_hot = pd.DataFrame(
        np.stack(
            [sdf["event_type"].to_numpy() == cls for cls in classes], axis=1
        ).astype(float),
        columns=classes,
        index=sdf.index,
    )
    cumulative = one_hot.groupby(sdf["sequence_id"], sort=False).cumsum()
    seq_position = sdf.groupby("sequence_id", sort=False).cumcount() + 1
    out = {
        "position": seq_position.astype(float),
        "log_position": np.log1p(seq_position),
    }
    for cls in classes:
        out[f"exp_share_{cls}"] = cumulative[cls] / seq_position
    return pd.DataFrame(out, index=sdf.index)


def _build_event_context(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    out = {}
    for column, name in (
        ("severity", "last_severity"),
        ("shift_code", "last_shift_code"),
        ("operator_group", "last_operator_group"),
    ):
        if column in sdf.columns:
            out[name] = sdf[column]
    return pd.DataFrame(out, index=sdf.index)


def _build_system(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    out = {}
    for column in ("device_family", "firmware_channel"):
        if column in sdf.columns:
            out[column] = sdf[column]
    return pd.DataFrame(out, index=sdf.index)


def _build_sensors(sdf: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    sensor_cols = [c for c in SENSOR_COLUMNS if c in sdf.columns]
    if not sensor_cols:
        raise ValueError(
            "Sensors feature group requested but no sensor columns present."
        )

    out = {}
    for column in sensor_cols:
        out[column] = sdf[column].astype(float)
    if {"temperature_reading", "temp_probe_b"}.issubset(sensor_cols):
        out["temperature_probe_gap"] = (
            sdf["temperature_reading"] - sdf["temp_probe_b"]
        ).abs()
    if {"vibration_reading", "vibration_probe_b"}.issubset(sensor_cols):
        out["vibration_probe_gap"] = (
            sdf["vibration_reading"] - sdf["vibration_probe_b"]
        ).abs()

    # Real (measured) rows = any sensor value present. Synthetic rollout rows
    # carry NaN sensors, so this count degrades as the hollow tail grows.
    any_sensor = sdf[sensor_cols].notna().any(axis=1).astype(float)
    for window in config.window_sizes:
        rolled_values = (
            sdf[sensor_cols]
            .groupby(sdf["sequence_id"], sort=False)
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        for column in sensor_cols:
            out[f"{column}_mean_w{window}"] = rolled_values[column]
        rolled_count = (
            any_sensor.groupby(sdf["sequence_id"], sort=False)
            .rolling(window, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )
        out[f"n_real_w{window}"] = rolled_count
    return pd.DataFrame(out, index=sdf.index)


FEATURE_GROUPS: dict[str, FeatureGroup] = {
    group.name: group
    for group in (
        FeatureGroup("last_events", requires_sensors=False, builder=_build_last_events),
        FeatureGroup("streaks", requires_sensors=False, builder=_build_streaks),
        FeatureGroup(
            "window_shares", requires_sensors=False, builder=_build_window_shares
        ),
        FeatureGroup(
            "time_since_last", requires_sensors=False, builder=_build_time_since_last
        ),
        FeatureGroup(
            "rows_since_last", requires_sensors=False, builder=_build_rows_since_last
        ),
        FeatureGroup("gaps", requires_sensors=False, builder=_build_gaps),
        FeatureGroup("expanding", requires_sensors=False, builder=_build_expanding),
        FeatureGroup(
            "event_context", requires_sensors=False, builder=_build_event_context
        ),
        FeatureGroup("system", requires_sensors=False, builder=_build_system),
        FeatureGroup("sensors", requires_sensors=True, builder=_build_sensors),
    )
}


def _sort_by_sequence(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a (sequence_id, event_index) sorted copy plus the sort order."""
    codes = pd.factorize(df["sequence_id"], sort=False)[0]
    order = np.lexsort((df["event_index"].to_numpy(), codes))
    return df.iloc[order].copy(), order


def build_features(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Build causal transition features aligned 1:1 with ``df``'s rows.

    Row ``t``'s features describe the history up to and including event ``t``
    and are meant to predict ``event_type[t+1]``. The output preserves the
    input's row order and index.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    unknown = set(config.feature_groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")

    sdf, order = _sort_by_sequence(df)
    frames = [
        FEATURE_GROUPS[name].builder(sdf, config) for name in config.feature_groups
    ]
    features = pd.concat(frames, axis=1)
    inverse = np.argsort(order)
    features = features.iloc[inverse].reset_index(drop=True)
    features.index = df.index
    return features


def _data_fingerprint(df: pd.DataFrame) -> str:
    sample = df["sequence_id"].iloc[[0, -1]].tolist()
    digest = hashlib.sha1()
    digest.update(str(sample).encode())
    digest.update(str(len(df)).encode())
    digest.update(str(df["sequence_id"].nunique()).encode())
    digest.update(
        pd.util.hash_pandas_object(df["timestamp"], index=False)
        .sum()
        .__str__()
        .encode()
    )
    return digest.hexdigest()[:16]


def build_features_cached(
    df: pd.DataFrame, config: FeatureConfig, *, cache_token: str = ""
) -> pd.DataFrame:
    """Disk-cached :func:`build_features` (pickle under ``cache_dir``).

    The cache key covers every config field that changes feature values plus a
    fingerprint of the data. Pass ``cache_token`` to force-bust (e.g. after
    sensor-dropout masking, which changes values without changing the
    fingerprint).
    """
    if not config.use_cache:
        return build_features(df, config)

    key_src = str(config.cache_key_fields()) + _data_fingerprint(df) + cache_token
    key = hashlib.sha1(key_src.encode()).hexdigest()[:20]
    path = os.path.join(config.cache_dir, f"features_{key}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)

    features = build_features(df, config)
    os.makedirs(config.cache_dir, exist_ok=True)
    features.to_pickle(path)
    return features
