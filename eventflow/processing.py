"""Leakage-safe, configurable preprocessing for EventFlow event records."""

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


def add_expert_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add past-only features, sorting histories and restoring the input row order.

    History is limited to the supplied DataFrame. For within-sequence splits,
    include earlier rows as context or generate these features before splitting.
    """
    result = df.copy()
    order = None
    if "sequence_id" in result.columns:
        time_column = next(
            (column for column in ["event_index", "timestamp"] if column in result),
            None,
        )
        if time_column is not None:
            order = np.lexsort(
                (result[time_column].to_numpy(), result["sequence_id"].to_numpy())
            )
            result = result.iloc[order].copy()

        groups = result.groupby("sequence_id", sort=False)
        if "timestamp" in result.columns:
            result["time_since_last_event"] = groups["timestamp"].diff()
        if "event_type" in result.columns:
            result["previous_event_type"] = groups["event_type"].shift()
        if "subsystem" in result.columns:
            result["previous_subsystem"] = groups["subsystem"].shift()

    probe_pairs = {
        "temperature_probe_gap": ("temperature_reading", "temp_probe_b"),
        "vibration_probe_gap": ("vibration_reading", "vibration_probe_b"),
    }
    for feature, (primary, probe) in probe_pairs.items():
        if {primary, probe}.issubset(result.columns):
            result[feature] = (result[primary] - result[probe]).abs()

    return result if order is None else result.iloc[np.argsort(order)]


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
        features: Literal["none", "expert"] = "none",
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
        self.features = features
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.drop_columns = drop_columns
        self.random_state = random_state

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataProcessor expects a pandas DataFrame.")

        result = df.copy()
        if self.features == "expert":
            result = add_expert_features(result)
        elif self.features != "none":
            raise ValueError(f"Unsupported features option: {self.features}")

        return _normalize_missing_values(result)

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
