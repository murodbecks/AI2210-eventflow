"""Model wrappers exposing one common next-event interface.

Every model — classical or deep — implements ``fit`` / ``predict_proba`` with
probabilities returned as a DataFrame whose columns are the global class
list. This lets the experiment runner, the forecasting engine, and future
models (GRU, transformer) share the exact same harness.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class NextEventModel(ABC):
    """Interface for next-event probability models."""

    classes_: list[str]

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_eval: pd.DataFrame | None = None,
        y_eval: pd.Series | None = None,
    ) -> "NextEventModel":
        """Fit on transition rows; optional eval rows for early stopping."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Class probabilities with columns = ``self.classes_`` and X's index."""

    def predict_log_loss(self, X: pd.DataFrame, y: pd.Series) -> pd.Series:
        """Per-row cost ``-log p(true class)`` (diagnostic helper)."""
        proba = self.predict_proba(X)
        p = np.clip(proba.to_numpy(), 1e-15, 1.0)
        col = {cls: i for i, cls in enumerate(self.classes_)}
        idx = y.map(col).to_numpy().astype(int)
        return pd.Series(-np.log(p[np.arange(len(idx)), idx]), index=X.index)
