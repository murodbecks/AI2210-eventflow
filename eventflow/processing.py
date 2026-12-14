"""Leakage-safe, configurable preprocessing for EventFlow event records."""

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from eventflow.utils import SEED


def get_numeric_column_names(df: pd.DataFrame) -> list[str]:
    """Return numeric columns, excluding booleans."""
    return [
        column
        for column in df.columns
        if is_numeric_dtype(df[column].dtype) and not is_bool_dtype(df[column].dtype)
    ]


def get_categorical_column_names(df: pd.DataFrame) -> list[str]:
    """Return string, object, categorical, and boolean columns."""
    return [
        column
        for column in df.columns
        if is_string_dtype(df[column].dtype)
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or is_bool_dtype(df[column].dtype)
        or df[column].dtype == object
    ]


# Redundant probe pairs measuring the same quantity: their disagreement is a
# fault signal.
PROBE_PAIRS: dict[str, tuple[str, str]] = {
    "temperature_probe_gap": ("temperature_reading", "temp_probe_b"),
    "vibration_probe_gap": ("vibration_reading", "vibration_probe_b"),
}


# Sensor measurement columns (the real data has all 16; tests use a subset).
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

# History feature groups (see :func:`add_history_features`); each one is an
# ablation unit and an input name for :func:`build_inputs`.
HISTORY_GROUPS: tuple[str, ...] = (
    "window_shares",
    "streaks",
    "time_since",
    "rows_since",
    "gaps",
    "expanding",
    "sensors",
)


def _rolling(values, events: pd.DataFrame, window: int, stat: str):
    """Trailing per-sequence rolling statistic over the last ``window`` rows
    (``events`` sorted, clean index; ``values`` aligned with it)."""
    rolled = values.groupby(events["sequence_id"], sort=False).rolling(
        window, min_periods=1
    )
    return getattr(rolled, stat)().reset_index(level=0, drop=True)


def add_history_features(
    df: pd.DataFrame,
    *,
    groups: tuple[str, ...] | list[str] = HISTORY_GROUPS,
    window_sizes: tuple[int, ...] = (10, 20, 50),
    classes: list[str] | None = None,
) -> pd.DataFrame:
    """Add causal summaries of the recent history, one row per event.

    Row ``t`` uses events ``0..t`` of its own sequence only, so this is safe
    before splitting. Groups (``W`` = a window size, ``{c}`` = an event class):

    - ``window_shares``: ``share_{c}_w{W}``, fraction of the last ``W`` events
    - ``streaks``: ``event_streak_len``, length of the current run
    - ``time_since``: ``time_since_{c}``, time since ``c`` last occurred before now
    - ``rows_since``: ``rows_since_{c}``, events since ``c`` last occurred before now
    - ``gaps``: ``dt_last``, ``log_dt_last``, ``dt_mean_w{W}``, ``dt_max_w{W}``,
      ``time_since_start``
    - ``expanding``: ``position``, ``log_position``, ``exp_share_{c}`` (all-time share)
    - ``sensors``: ``*_probe_gap``, ``{sensor}_mean_w{W}`` over the available
      readings, ``n_real_w{W}`` (rows of the window that carried a reading)

    ``classes`` pins the per-class columns (pass the training classes at
    predict time); ``None`` derives them from ``df``.
    """
    unknown = set(groups) - set(HISTORY_GROUPS)
    if unknown:
        raise ValueError(f"Unknown history feature groups: {sorted(unknown)}")
    result = df.copy()
    if not groups or not {"sequence_id", "event_type"} <= set(result.columns):
        return result

    order = np.lexsort(
        (result["event_index"].to_numpy(), result["sequence_id"].to_numpy())
    )
    events = result.iloc[order].reset_index(drop=True)
    event = events["event_type"]
    position = event.groupby(events["sequence_id"], sort=False).cumcount() + 1

    def per_sequence(values):
        return values.groupby(events["sequence_id"], sort=False)

    classes = classes or sorted(event.dropna().unique().tolist())
    is_class = pd.DataFrame(
        {cls: event.eq(cls).to_numpy(dtype=float) for cls in classes}
    )
    count_so_far = per_sequence(is_class).cumsum()
    out: dict[str, pd.Series | np.ndarray] = {}

    if "window_shares" in groups:
        for window in window_sizes:
            # Shift the running count (not the 0/1 flag) back by `window` rows.
            count_before = per_sequence(count_so_far).shift(window).fillna(0.0)
            in_window = count_so_far - count_before
            seen = np.minimum(position, window).astype(float)
            for cls in classes:
                out[f"share_{cls}_w{window}"] = in_window[cls] / seen

    if "streaks" in groups:
        starts_run = event.ne(event.shift()) | position.eq(1)
        run_id = per_sequence(starts_run).cumsum()
        out["event_streak_len"] = (
            events.groupby([events["sequence_id"], run_id], sort=False).cumcount() + 1
        )

    now = events["timestamp"]
    if "time_since" in groups:
        for cls in classes:
            seen_at = per_sequence(now.where(event.eq(cls))).ffill()
            last_before_now = per_sequence(seen_at).shift(1)
            out[f"time_since_{cls}"] = now - last_before_now

    if "rows_since" in groups:
        for cls in classes:
            seen_position = per_sequence(position.where(event.eq(cls))).ffill()
            out[f"rows_since_{cls}"] = position - seen_position

    if "gaps" in groups:
        dt = per_sequence(now).diff()
        out["dt_last"] = dt
        out["log_dt_last"] = np.log1p(dt.clip(lower=0))
        for window in window_sizes:
            out[f"dt_mean_w{window}"] = _rolling(dt, events, window, "mean")
            out[f"dt_max_w{window}"] = _rolling(dt, events, window, "max")
        out["time_since_start"] = now - per_sequence(now).transform("first")

    if "expanding" in groups:
        out["position"] = position.astype(float)
        out["log_position"] = np.log1p(position)
        for cls in classes:
            out[f"exp_share_{cls}"] = count_so_far[cls] / position

    if "sensors" in groups:
        sensors = [column for column in SENSOR_COLUMNS if column in events]
        if not sensors:
            raise ValueError("sensors group requested but no sensor columns present")
        for name, (primary, probe) in PROBE_PAIRS.items():
            if {primary, probe} <= set(sensors):
                out[name] = (events[primary] - events[probe]).abs()
        has_reading = events[sensors].notna().any(axis=1).astype(float)
        for window in window_sizes:
            means = _rolling(events[sensors].astype(float), events, window, "mean")
            for column in sensors:
                out[f"{column}_mean_w{window}"] = means[column]
            out[f"n_real_w{window}"] = _rolling(has_reading, events, window, "sum")

    features = pd.DataFrame(out).iloc[np.argsort(order)].reset_index(drop=True)
    # One positional 2-D assignment: index-agnostic (duplicate labels ok).
    result[features.columns.tolist()] = features.to_numpy()
    return result


# The event's own categorical fields, as strings so they count as categories.
# ``subsystem`` is left out: it is a function of ``event_type`` (EDA).
EVENT_FIELDS: tuple[str, ...] = (
    "event_type",
    "severity",
    "shift_code",
    "operator_group",
    "device_family",
    "firmware_channel",
)
START_TOKEN = "START"  # a lag that reaches before the sequence starts
LAYOUT_COLUMNS = [
    "sequence_id",
    "event_index",
]  # kept for the sequence layout, never inputs


def sorted_events(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The frame sorted by (sequence_id, event_index), plus the sort order."""
    codes = pd.factorize(df["sequence_id"], sort=False)[0]
    order = np.lexsort((df["event_index"].to_numpy(), codes))
    return df.iloc[order], order


SPIKE_WINDOW = 5  # a reading is compared with its sequence's last 5 readings
SENSOR_FILLS = ("median", "last", "ewma")
EWMA_ALPHA = 0.3


class SensorCleaner:
    """Past-only sensor cleaning fitted on training histories (EDA 3, report §5.3).

    ``spike_k`` > 0 marks a reading as a spike when it lies more than
    ``spike_k`` typical steps from the median of its sequence's previous
    ``SPIKE_WINDOW`` readings (typical step: robust spread, 1.4826 x MAD, of
    event-to-event changes in the training rows). Spikes are replaced by the
    sensor's training median, the sequence's last valid reading (``"last"``)
    or its EWMA (``"ewma"``), both over past readings only, and flagged in
    ``was_spike_<sensor>``. Readings that were already missing stay missing.

    ``clip`` > 0 caps each sensor at its training ``clip`` / ``1 - clip``
    quantiles. ``fill`` ``"last"`` / ``"ewma"`` fills missing readings from
    the sequence's own past and flags them in ``was_blank_<sensor>``; a
    sequence's first blanks stay missing (the processor's training median).
    With everything off, ``transform`` returns its input unchanged.
    """

    def __init__(
        self,
        spike_k: float = 0.0,
        spike_fill: str = "median",
        clip: float = 0.0,
        fill: str = "median",
    ):
        if spike_fill not in SENSOR_FILLS or fill not in SENSOR_FILLS:
            raise ValueError(f"spike_fill and fill must be one of {SENSOR_FILLS}")
        self.spike_k, self.spike_fill, self.clip, self.fill = (
            spike_k,
            spike_fill,
            clip,
            fill,
        )

    @property
    def active(self) -> bool:
        return bool(self.spike_k or self.clip or self.fill != "median")

    @property
    def flag_columns(self) -> list[str]:
        spikes = [f"was_spike_{column}" for column in self.step_]
        blanks = [f"was_blank_{column}" for column in self.sensors_]
        return spikes + (blanks if self.fill != "median" else [])

    @staticmethod
    def _past(values: pd.Series, sequences: pd.Series, how: str) -> np.ndarray:
        """Per-sequence last valid value (``"last"``) or EWMA up to each row."""
        by_sequence = values.groupby(sequences, sort=False)
        if how == "last":
            return by_sequence.ffill().to_numpy()
        return by_sequence.transform(
            lambda v: v.ewm(alpha=EWMA_ALPHA, ignore_na=True).mean()
        ).to_numpy()

    def _spikes(self, events: pd.DataFrame, column: str) -> np.ndarray:
        """Spike mask of ``column`` over ``events`` sorted by (sequence, event)."""
        by_sequence = events.groupby("sequence_id", sort=False)[column]
        past = np.column_stack(
            [by_sequence.shift(i) for i in range(1, SPIKE_WINDOW + 1)]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN past
            median = np.nanmedian(past, axis=1)
        # NaN distances (no past yet, or a missing reading) never count.
        return (
            np.abs(events[column].to_numpy() - median)
            > self.spike_k * self.step_[column]
        )

    def _replace_spikes(self, events: pd.DataFrame) -> pd.DataFrame:
        for column in self.step_:
            spike = self._spikes(events, column)
            events[f"was_spike_{column}"] = spike.astype(float)
            if not spike.any():
                continue
            if self.spike_fill == "median":
                past = np.full(len(events), np.nan)
            else:
                blanked = events[column].mask(spike)
                past = self._past(blanked, events["sequence_id"], self.spike_fill)
            value = np.where(np.isnan(past), self.median_[column], past)
            events[column] = np.where(spike, value, events[column].to_numpy())
        return events

    def fit(self, histories: pd.DataFrame) -> "SensorCleaner":
        self.sensors_ = [column for column in SENSOR_COLUMNS if column in histories]
        events, _ = sorted_events(histories)
        events = events.copy()
        self.step_: dict[str, float] = {}
        self.median_: dict[str, float] = {}
        if self.spike_k:
            by_sequence = events.groupby("sequence_id", sort=False)
            for column in self.sensors_:
                diffs = by_sequence[column].diff().to_numpy()
                diffs = diffs[np.isfinite(diffs)]
                step = 1.4826 * np.median(np.abs(diffs - np.median(diffs)))
                if step > 0:
                    self.step_[column] = float(step)
            for column in self.step_:
                kept = events[column].mask(self._spikes(events, column))
                self.median_[column] = float(kept.median())
            events = self._replace_spikes(events)
        self.limits_: dict[str, tuple[float, float]] = {}
        if self.clip:
            for column in self.sensors_:
                values = events[column].to_numpy(dtype=float)
                low, high = np.nanquantile(values, [self.clip, 1 - self.clip])
                self.limits_[column] = (float(low), float(high))
        return self

    def transform(self, histories: pd.DataFrame) -> pd.DataFrame:
        """``histories`` cleaned, rows in input order, plus the flag columns."""
        if not self.active:
            return histories
        events, order = sorted_events(histories)
        events = events.copy()
        if self.spike_k:
            events = self._replace_spikes(events)
        for column, (low, high) in self.limits_.items():
            events[column] = events[column].clip(low, high)  # NaN stays NaN
        if self.fill != "median":
            for column in self.sensors_:
                blank = events[column].isna()
                # Causal: row t sees readings 0..t of its own sequence only.
                past = self._past(events[column], events["sequence_id"], self.fill)
                events[f"was_blank_{column}"] = blank.astype(float)
                events[column] = events[column].where(~blank, past)
        return events.iloc[np.argsort(order)]


def build_inputs(
    df: pd.DataFrame,
    inputs: tuple[str, ...] = ("raw", "lags"),
    *,
    n_lags: int = 5,
    window_sizes: tuple[int, ...] = (10, 20, 50),
    classes: list[str] | None = None,
) -> pd.DataFrame:
    """The per-event input frame every model consumes, aligned with ``df``'s rows.

    ``inputs`` names what each row carries:

    - ``"raw"``: the event's own columns — ``EVENT_FIELDS``, the sensors,
      ``position`` (its ``event_index``) and ``log_gap`` (time since the
      previous event; 0 for the first one). The raw ``timestamp`` is replaced
      by the gap: an absolute time is an arbitrary per-sequence offset.
    - ``"lags"``: ``event_lag_k``, the event identity ``k`` events back
      (``START`` at the sequence start), for ``k < n_lags``.
    - any history feature groups by name, or ``"history"`` for all of them
      (:func:`add_history_features`, windows of ``window_sizes`` events;
      ``"history"`` skips ``sensors`` when ``df`` has no sensor columns).

    ``sequence_id`` and ``event_index`` are kept for the sequence layout and
    are never inputs.
    """
    names = set(inputs)
    unknown = names - ({"raw", "lags", "history"} | set(HISTORY_GROUPS))
    if unknown:
        raise ValueError(f"Unknown inputs: {sorted(unknown)}")
    if "history" in names:  # every group the data supports
        has_sensors = any(column in df for column in SENSOR_COLUMNS)
        groups = [g for g in HISTORY_GROUPS if g != "sensors" or has_sensors]
    else:
        groups = [group for group in HISTORY_GROUPS if group in names]
    work = (
        add_history_features(
            df, groups=groups, window_sizes=window_sizes, classes=classes
        )
        if groups
        else df.copy()
    )
    columns: list[str] = []

    if "raw" in names:
        for column in EVENT_FIELDS:
            if column in work:
                work[column] = work[column].astype("string")
                columns.append(column)
        columns += [column for column in SENSOR_COLUMNS if column in work]
        work["position"] = work["event_index"]
        events, order = sorted_events(work)
        gap = events.groupby("sequence_id", sort=False)["timestamp"].diff()
        work["log_gap"] = np.log1p(
            gap.clip(lower=0.0).fillna(0.0).to_numpy()[np.argsort(order)]
        )
        columns += ["position", "log_gap"]

    if "lags" in names:
        events, order = sorted_events(work)
        lag = events.groupby("sequence_id", sort=False)["event_type"]
        for k in range(n_lags):
            values = np.empty(len(work), dtype=object)
            values[order] = lag.shift(k).fillna(START_TOKEN).to_numpy()
            work[f"event_lag_{k}"] = values
            columns.append(f"event_lag_{k}")

    columns += [column for column in work.columns if column not in df.columns]
    return work[LAYOUT_COLUMNS + list(dict.fromkeys(columns))]


def _normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize blank strings and pandas missing values for scikit-learn."""
    result = df.replace({pd.NA: np.nan}).copy()
    for column in get_categorical_column_names(result):
        series = result[column].astype(object)
        blank = series.notna() & series.astype(str).str.strip().eq("")
        result[column] = series.mask(blank, np.nan).where(series.notna(), np.nan)
    return result


class DataProcessor(BaseEstimator, TransformerMixin):
    """Fit preprocessing on training data and apply it to any later data split.

    Parameters are intentionally limited to the options most useful for model
    comparisons and hyperparameter tuning. Identifiers and target columns can be
    removed with ``drop_columns``. Numeric and categorical columns are inferred
    from dtypes unless explicit column lists are supplied. For EventFlow, pass
    ``drop_columns=["sequence_id"]`` to avoid one-hot encoding thousands of IDs.
    Use ``imputer_kwargs`` to override defaults, for example ``{"strategy": "mean"}``.
    """

    def __init__(
        self,
        *,
        numerical_imputer: Literal["simple", "iterative", "knn", "none"] = "simple",
        imputer_kwargs: dict | None = None,
        add_missing_indicators: bool = False,
        scaler: Literal["standard", "minmax", "robust", "none"] = "none",
        categorical_imputer: Literal[
            "most_frequent", "constant", "none"
        ] = "most_frequent",
        categorical_encoder: Literal["one_hot", "ordinal", "none"] = "one_hot",
        numeric_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        drop_columns: list[str] | None = None,
        random_state: int = SEED,
    ):
        self.numerical_imputer = numerical_imputer
        self.imputer_kwargs = imputer_kwargs
        self.add_missing_indicators = add_missing_indicators
        self.scaler = scaler
        self.categorical_imputer = categorical_imputer
        self.categorical_encoder = categorical_encoder
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.drop_columns = drop_columns
        self.random_state = random_state

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataProcessor expects a pandas DataFrame.")
        return _normalize_missing_values(df)

    def _resolve_columns(self, df: pd.DataFrame) -> None:
        requested_drops = list(self.drop_columns or [])
        unknown_drops = set(requested_drops) - set(df.columns)
        if unknown_drops:
            raise ValueError(
                f"Unknown columns in drop_columns: {sorted(unknown_drops)}"
            )

        # Columns empty during fitting cannot be imputed reliably. The same
        # fitted schema is applied to validation and test data.
        self.empty_columns_ = [
            column
            for column in df.columns
            if column not in requested_drops and df[column].isna().all()
        ]
        self.dropped_columns_ = requested_drops + self.empty_columns_
        available = [
            column for column in df.columns if column not in self.dropped_columns_
        ]

        explicit_numeric = list(self.numeric_columns or [])
        explicit_categorical = list(self.categorical_columns or [])
        unknown = (set(explicit_numeric) | set(explicit_categorical)) - set(available)
        if unknown:
            raise ValueError(f"Unknown or empty selected columns: {sorted(unknown)}")

        overlap = set(explicit_numeric) & set(explicit_categorical)
        if overlap:
            raise ValueError(
                f"Columns cannot be both numeric and categorical: {sorted(overlap)}"
            )

        if self.numeric_columns is None:
            self.numeric_columns_ = [
                column
                for column in get_numeric_column_names(df[available])
                if column not in explicit_categorical
            ]
        else:
            self.numeric_columns_ = explicit_numeric

        if self.categorical_columns is None:
            numeric = set(self.numeric_columns_)
            self.categorical_columns_ = [
                column
                for column in get_categorical_column_names(df[available])
                if column not in numeric
            ]
        else:
            self.categorical_columns_ = explicit_categorical

    def _make_numerical_imputer(self):
        defaults = {
            "simple": {"strategy": "median"},
            "iterative": {"max_iter": 10, "random_state": self.random_state},
            "knn": {"n_neighbors": 5, "weights": "distance"},
        }
        if self.numerical_imputer == "none":
            return None
        if self.numerical_imputer not in defaults:
            raise ValueError(f"Unsupported numerical imputer: {self.numerical_imputer}")

        kwargs = defaults[self.numerical_imputer] | (self.imputer_kwargs or {})
        imputers = {
            "simple": SimpleImputer,
            "iterative": IterativeImputer,
            "knn": KNNImputer,
        }
        return imputers[self.numerical_imputer](**kwargs)

    def _make_scaler(self):
        scalers = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler,
        }
        if self.scaler == "none":
            return None
        if self.scaler not in scalers:
            raise ValueError(f"Unsupported scaler: {self.scaler}")
        return scalers[self.scaler]()

    def _make_categorical_imputer(self):
        if self.categorical_imputer == "most_frequent":
            return SimpleImputer(strategy="most_frequent")
        if self.categorical_imputer == "constant":
            return SimpleImputer(strategy="constant", fill_value="__MISSING__")
        if self.categorical_imputer == "none":
            return None
        raise ValueError(f"Unsupported categorical imputer: {self.categorical_imputer}")

    def _make_categorical_encoder(self):
        if self.categorical_encoder == "one_hot":
            return OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype=np.float32
            )
        if self.categorical_encoder == "ordinal":
            return OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            )
        if self.categorical_encoder == "none":
            return None
        raise ValueError(f"Unsupported categorical encoder: {self.categorical_encoder}")

    def fit(self, X: pd.DataFrame, y=None):
        """Learn preprocessing statistics from the training split only."""
        prepared = self._prepare_features(X)
        self._resolve_columns(prepared)
        self.feature_columns_in_ = list(prepared.columns)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)

        numeric = prepared[self.numeric_columns_]
        categorical = prepared[self.categorical_columns_]

        self.missing_indicator_ = None
        if self.add_missing_indicators and self.numeric_columns_:
            self.missing_indicator_ = MissingIndicator(
                features="missing-only", sparse=False, error_on_new=False
            )
            self.missing_indicator_.fit(numeric)
            self.missing_columns_ = list(
                numeric.columns[self.missing_indicator_.features_]
            )
        else:
            self.missing_columns_ = []

        self.numerical_imputer_ = self._make_numerical_imputer()
        if self.numerical_imputer_ is not None and self.numeric_columns_:
            self.numerical_imputer_.fit(numeric)

        numeric_after_imputation = numeric
        if self.numerical_imputer_ is not None and self.numeric_columns_:
            numeric_after_imputation = self.numerical_imputer_.transform(numeric)

        self.scaler_ = self._make_scaler()
        if self.scaler_ is not None and self.numeric_columns_:
            self.scaler_.fit(numeric_after_imputation)

        self.categorical_imputer_ = self._make_categorical_imputer()
        if self.categorical_imputer_ is not None and self.categorical_columns_:
            self.categorical_imputer_.fit(categorical)

        categorical_after_imputation = categorical
        if self.categorical_imputer_ is not None and self.categorical_columns_:
            categorical_after_imputation = self.categorical_imputer_.transform(
                categorical
            )

        self.categorical_encoder_ = self._make_categorical_encoder()
        if self.categorical_encoder_ is not None and self.categorical_columns_:
            self.categorical_encoder_.fit(categorical_after_imputation)

        return self

    def _check_transform_schema(self, prepared: pd.DataFrame) -> None:
        required = set(self.numeric_columns_) | set(self.categorical_columns_)
        missing = required - set(prepared.columns)
        if missing:
            raise ValueError(
                f"Data is missing fitted feature columns: {sorted(missing)}"
            )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform a split using statistics learned by :meth:`fit`."""
        check_is_fitted(self, "feature_columns_in_")
        prepared = self._prepare_features(X)
        self._check_transform_schema(prepared)
        result = pd.DataFrame(index=prepared.index)

        numeric = prepared[self.numeric_columns_]
        if self.missing_indicator_ is not None:
            indicators = self.missing_indicator_.transform(numeric)
            indicator_names = [
                f"is_{column}_missing" for column in self.missing_columns_
            ]
            result[indicator_names] = pd.DataFrame(
                indicators, columns=indicator_names, index=prepared.index
            )

        if self.numeric_columns_:
            numeric_values = numeric
            if self.numerical_imputer_ is not None:
                numeric_values = self.numerical_imputer_.transform(numeric_values)
            if self.scaler_ is not None:
                numeric_values = self.scaler_.transform(numeric_values)
            result[self.numeric_columns_] = pd.DataFrame(
                numeric_values, columns=self.numeric_columns_, index=prepared.index
            )

        if self.categorical_columns_:
            categorical_values = prepared[self.categorical_columns_]
            if self.categorical_imputer_ is not None:
                categorical_values = self.categorical_imputer_.transform(
                    categorical_values
                )

            if self.categorical_encoder_ is None:
                categorical_names = self.categorical_columns_
            else:
                categorical_values = self.categorical_encoder_.transform(
                    categorical_values
                )
                categorical_names = self.categorical_encoder_.get_feature_names_out(
                    self.categorical_columns_
                )

            result[categorical_names] = pd.DataFrame(
                categorical_values, columns=categorical_names, index=prepared.index
            )

        return result

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output names after imputation, scaling, and encoding."""
        check_is_fitted(self, "feature_columns_in_")
        names = [f"is_{column}_missing" for column in self.missing_columns_]
        names.extend(self.numeric_columns_)

        if self.categorical_encoder_ is None:
            names.extend(self.categorical_columns_)
        elif self.categorical_columns_:
            names.extend(
                self.categorical_encoder_.get_feature_names_out(
                    self.categorical_columns_
                )
            )
        return np.asarray(names, dtype=object)


def embedding_processor(**overrides) -> DataProcessor:
    """Preprocessing for networks with ``nn.Embedding`` inputs: ordinal category
    codes, median-imputed and z-scored numerics (fitted on training rows only)."""
    return DataProcessor(
        numerical_imputer="simple",
        scaler="standard",
        categorical_imputer="constant",
        categorical_encoder="ordinal",
        **overrides,
    )
