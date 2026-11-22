"""Causal, group-based feature building for next-event prediction.

How to read this file
---------------------
- :func:`build_features` is the entry point. It sorts the events by
  ``(sequence_id, event_index)``, runs every enabled feature group, glues the
  results together and restores the caller's row order.
- Each feature group is one ``_build_<name>`` function below. It receives the
  sorted events and returns a DataFrame of new columns (same index).
- The small helpers in "Per-sequence helpers" hide the repeated pandas
  plumbing (``groupby("sequence_id")`` + shift / cumsum / rolling).

The one rule: no peeking into the future
----------------------------------------
Every feature at row ``t`` uses events ``0..t`` of the *same* sequence only;
row ``t``'s features predict ``event_type[t+1]``. That is guaranteed by only
ever using per-sequence groupby with forward-looking-free operations (shift by
a positive amount, cumsum, ffill, trailing rolling windows) and is checked by
the future-mutation causality test in ``tests/test_features.py``.

Design invariants
-----------------
- **One implementation for training and rollout.** The recursive forecaster
  calls the same :func:`build_features` on extended histories and keeps the
  last row, so there is no train/serve skew.
- **Fixed class vocabulary.** Per-class columns (window shares,
  time-since-last, expanding shares) are built for
  ``FeatureConfig.event_classes`` when given, so training frames and rollout
  frames always have identical columns.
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

# Bump whenever a change to this file alters the *values* of existing
# features (bug fixes, changed definitions). Adding a new group does not need
# a bump. The version is part of the feature cache key (so stale pickles are
# never reused) and of every run's wandb group / result record (so numbers
# from different feature code are never compared by accident).
#   1: original pipeline
#   2: window_shares fixed (shift the running count, not the 0/1 flag)
FEATURES_VERSION = 2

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

# Pairs of redundant probes measuring the same quantity; their disagreement is
# a useful fault signal. Maps output column -> (primary, secondary probe).
PROBE_PAIRS: dict[str, tuple[str, str]] = {
    "temperature_probe_gap": ("temperature_reading", "temp_probe_b"),
    "vibration_probe_gap": ("vibration_reading", "vibration_probe_b"),
}


# --------------------------------------------------------------------------
# Per-sequence helpers
# --------------------------------------------------------------------------
# All helpers take the *sorted* events frame so rows of one sequence are
# contiguous and in time order.


def _per_sequence(values: pd.Series | pd.DataFrame, events: pd.DataFrame):
    """Group ``values`` by the sequence each row belongs to (keeps row order)."""
    return values.groupby(events["sequence_id"], sort=False)


def _position_in_sequence(events: pd.DataFrame) -> pd.Series:
    """1-based count of events seen so far in each sequence (1, 2, 3, ...)."""
    return events.groupby("sequence_id", sort=False).cumcount() + 1


def _rolling(
    values: pd.Series | pd.DataFrame, events: pd.DataFrame, window: int, stat: str
):
    """Trailing per-sequence rolling ``stat`` ("mean", "max", "sum") over
    the last ``window`` rows, using whatever rows exist at the start."""
    rolled = _per_sequence(values, events).rolling(window, min_periods=1)
    return getattr(rolled, stat)().reset_index(level=0, drop=True)


def _event_classes(events: pd.DataFrame, config: FeatureConfig) -> list[str]:
    """Class vocabulary for per-class columns (fixed list when configured)."""
    if config.event_classes is None:
        return sorted(events["event_type"].dropna().unique().tolist())
    unknown = set(events["event_type"].dropna().unique()) - set(config.event_classes)
    if unknown:
        raise ValueError(
            "Data contains event classes not in FeatureConfig.event_classes: "
            f"{sorted(unknown)}"
        )
    return list(config.event_classes)


def _one_hot_events(events: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """One float column per class: 1.0 where the row's event is that class."""
    is_class = np.stack([events["event_type"].to_numpy() == c for c in classes], axis=1)
    return pd.DataFrame(is_class.astype(float), columns=classes, index=events.index)


# --------------------------------------------------------------------------
# Feature groups
# --------------------------------------------------------------------------


def _build_last_events(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """``last_event_k`` / ``last_subsystem_k``: the k-th most recent event.

    ``k = 1`` is the current row, ``k = 2`` the one before, and so on.
    """
    out = {}
    by_sequence = events.groupby("sequence_id", sort=False)
    for k in range(1, config.last_k + 1):
        out[f"last_event_{k}"] = by_sequence["event_type"].shift(k - 1)
        if "subsystem" in events.columns:
            out[f"last_subsystem_{k}"] = by_sequence["subsystem"].shift(k - 1)
    return pd.DataFrame(out, index=events.index)


def _streak_length(events: pd.DataFrame, column: str) -> pd.Series:
    """How many consecutive rows (ending here) share this row's ``column`` value.

    E.g. event types ``A A B B B`` give ``1 2 1 2 3``.
    """
    value = events[column]
    is_first_in_sequence = _position_in_sequence(events).eq(1)
    starts_new_run = value.ne(value.shift()) | is_first_in_sequence
    run_id = _per_sequence(starts_new_run, events).cumsum()
    return events.groupby(["sequence_id", run_id], sort=False).cumcount() + 1


def _build_streaks(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """``event_streak_len`` / ``subsystem_streak_len``: current run lengths."""
    out = {"event_streak_len": _streak_length(events, "event_type")}
    if "subsystem" in events.columns:
        out["subsystem_streak_len"] = _streak_length(events, "subsystem")
    return pd.DataFrame(out, index=events.index)


def _build_window_shares(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """``share_{class}_w{W}``: fraction of the last ``W`` events of each class.

    Early in a sequence (fewer than ``W`` events seen) the denominator is the
    number of events seen so far.
    """
    classes = _event_classes(events, config)
    one_hot = _one_hot_events(events, classes)
    count_so_far = _per_sequence(one_hot, events).cumsum()
    position = _position_in_sequence(events)

    out = {}
    for window in config.window_sizes:
        # Shift the running count (not the 0/1 flag) back by `window` rows.
        count_before_window = (
            _per_sequence(count_so_far, events).shift(window).fillna(0.0)
        )
        count_in_window = count_so_far - count_before_window
        events_in_window = np.minimum(position, window).astype(float)
        for cls in classes:
            out[f"share_{cls}_w{window}"] = count_in_window[cls] / events_in_window
    return pd.DataFrame(out, index=events.index)


def _build_time_since_last(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """``time_since_{class}``: time since that class last occurred *before* now.

    The current row is excluded on purpose: when the current event is class
    ``c`` itself, the feature reports the gap since the *previous* ``c`` (the
    observed inter-arrival time) rather than a useless constant 0. NaN until
    the class has been seen once.
    """
    classes = _event_classes(events, config)
    now = events["timestamp"]
    out = {}
    for cls in classes:
        time_of_cls = now.where(events["event_type"].eq(cls))
        last_seen_incl_now = _per_sequence(time_of_cls, events).ffill()
        last_seen_before_now = _per_sequence(last_seen_incl_now, events).shift(1)
        out[f"time_since_{cls}"] = now - last_seen_before_now
    return pd.DataFrame(out, index=events.index)


def _build_rows_since_last(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """``rows_since_{class}``: events since that class last occurred (0 = now).

    The row-count counterpart of ``time_since_last``: counting events instead
    of time exposes event-count periodicity (e.g. scheduled MAINTENANCE_CHECK
    about every 25-35 events) and phase length. NaN until the class has been
    seen once in the sequence.
    """
    classes = _event_classes(events, config)
    position = _position_in_sequence(events)
    out = {}
    for cls in classes:
        position_of_cls = position.where(events["event_type"].eq(cls))
        last_seen = _per_sequence(position_of_cls, events).ffill()
        out[f"rows_since_{cls}"] = position - last_seen
    return pd.DataFrame(out, index=events.index)


def _build_gaps(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Inter-event timing: last gap, rolling mean/max gap, time since start."""
    dt = events.groupby("sequence_id", sort=False)["timestamp"].diff()
    out = {
        "log_dt_last": np.log1p(dt.clip(lower=0)),
        "dt_last": dt,
    }
    for window in config.window_sizes:
        out[f"dt_mean_w{window}"] = _rolling(dt, events, window, "mean")
        out[f"dt_max_w{window}"] = _rolling(dt, events, window, "max")
    start_time = _per_sequence(events["timestamp"], events).transform("first")
    out["time_since_start"] = events["timestamp"] - start_time
    return pd.DataFrame(out, index=events.index)


def _build_expanding(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Position in the sequence and ``exp_share_{class}`` over *all* events so far."""
    classes = _event_classes(events, config)
    count_so_far = _per_sequence(_one_hot_events(events, classes), events).cumsum()
    position = _position_in_sequence(events)
    out = {
        "position": position.astype(float),
        "log_position": np.log1p(position),
    }
    for cls in classes:
        out[f"exp_share_{cls}"] = count_so_far[cls] / position
    return pd.DataFrame(out, index=events.index)


def _build_event_context(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Attributes of the current event, renamed ``last_*`` (as columns allow)."""
    renames = {
        "severity": "last_severity",
        "shift_code": "last_shift_code",
        "operator_group": "last_operator_group",
    }
    out = {new: events[old] for old, new in renames.items() if old in events.columns}
    return pd.DataFrame(out, index=events.index)


def _build_system(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Static machine attributes, passed through unchanged."""
    columns = [c for c in ("device_family", "firmware_channel") if c in events.columns]
    return pd.DataFrame({c: events[c] for c in columns}, index=events.index)


def _build_sensors(events: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Raw sensors, probe disagreement, rolling means and real-row counts.

    - ``<sensor>``: the current reading (NaN on synthetic rollout rows).
    - ``temperature_probe_gap`` / ``vibration_probe_gap``: |primary - probe B|.
    - ``<sensor>_mean_w{W}``: mean of the *available* readings in the window.
    - ``n_real_w{W}``: how many of the last ``W`` rows carried any reading;
      it shrinks as the synthetic (hollow) tail of a rollout grows.
    """
    sensor_cols = [c for c in SENSOR_COLUMNS if c in events.columns]
    if not sensor_cols:
        raise ValueError(
            "Sensors feature group requested but no sensor columns present."
        )

    out = {column: events[column].astype(float) for column in sensor_cols}
    for name, (primary, probe) in PROBE_PAIRS.items():
        if {primary, probe}.issubset(sensor_cols):
            out[name] = (events[primary] - events[probe]).abs()

    has_any_reading = events[sensor_cols].notna().any(axis=1).astype(float)
    for window in config.window_sizes:
        window_means = _rolling(events[sensor_cols], events, window, "mean")
        for column in sensor_cols:
            out[f"{column}_mean_w{window}"] = window_means[column]
        out[f"n_real_w{window}"] = _rolling(has_any_reading, events, window, "sum")
    return pd.DataFrame(out, index=events.index)


# --------------------------------------------------------------------------
# Registry and entry points
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureGroup:
    """A named, optional feature builder with sensor-dependency metadata."""

    name: str
    requires_sensors: bool
    builder: Callable[[pd.DataFrame, FeatureConfig], pd.DataFrame]


# Name -> group. Only "sensors" needs measurement columns, which is why the
# reduced (event/time-only) rollout config can drop it.
FEATURE_GROUPS: dict[str, FeatureGroup] = {
    group.name: group
    for group in (
        FeatureGroup("last_events", False, _build_last_events),
        FeatureGroup("streaks", False, _build_streaks),
        FeatureGroup("window_shares", False, _build_window_shares),
        FeatureGroup("time_since_last", False, _build_time_since_last),
        FeatureGroup("rows_since_last", False, _build_rows_since_last),
        FeatureGroup("gaps", False, _build_gaps),
        FeatureGroup("expanding", False, _build_expanding),
        FeatureGroup("event_context", False, _build_event_context),
        FeatureGroup("system", False, _build_system),
        FeatureGroup("sensors", True, _build_sensors),
    )
}


def _sort_by_sequence(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a (sequence_id, event_index) sorted copy plus the sort order.

    Sequences keep their order of first appearance; only rows within a
    sequence are reordered by ``event_index``.
    """
    sequence_codes = pd.factorize(df["sequence_id"], sort=False)[0]
    order = np.lexsort((df["event_index"].to_numpy(), sequence_codes))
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

    events, order = _sort_by_sequence(df)
    features = pd.concat(
        [
            FEATURE_GROUPS[name].builder(events, config)
            for name in config.feature_groups
        ],
        axis=1,
    )
    # Undo the sort so row i of the output matches row i of ``df``.
    features = features.iloc[np.argsort(order)].reset_index(drop=True)
    features.index = df.index
    return features


def _data_fingerprint(df: pd.DataFrame) -> str:
    """Cheap identity of a dataset (ids, size, timestamps) for the cache key."""
    first_and_last_ids = df["sequence_id"].iloc[[0, -1]].tolist()
    timestamp_hash = pd.util.hash_pandas_object(df["timestamp"], index=False).sum()
    digest = hashlib.sha1()
    digest.update(str(first_and_last_ids).encode())
    digest.update(str(len(df)).encode())
    digest.update(str(df["sequence_id"].nunique()).encode())
    digest.update(str(timestamp_hash).encode())
    return digest.hexdigest()[:16]


def build_features_cached(
    df: pd.DataFrame, config: FeatureConfig, *, cache_token: str = ""
) -> pd.DataFrame:
    """Disk-cached :func:`build_features` (pickle under ``cache_dir``).

    The cache key covers every config field that changes feature values,
    :data:`FEATURES_VERSION` and a fingerprint of the data. Pass
    ``cache_token`` to force-bust (e.g. after sensor-dropout masking, which
    changes values without changing the fingerprint). The key does not hash
    the code itself: bump ``FEATURES_VERSION`` when you change feature values.

    Writes are atomic (temp file + rename), so parallel Slurm array tasks that
    build the same features never read a half-written pickle.
    """
    if not config.use_cache:
        return build_features(df, config)

    key_source = (
        f"v{FEATURES_VERSION}"
        + str(config.cache_key_fields())
        + _data_fingerprint(df)
        + cache_token
    )
    key = hashlib.sha1(key_source.encode()).hexdigest()[:20]
    path = os.path.join(config.cache_dir, f"features_v{FEATURES_VERSION}_{key}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)

    features = build_features(df, config)
    os.makedirs(config.cache_dir, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    features.to_pickle(tmp_path)
    os.replace(tmp_path, path)
    return features
