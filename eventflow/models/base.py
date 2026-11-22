"""Model wrappers exposing one common next-event interface.

Every model — classical or deep — implements ``fit`` / ``predict_proba`` with
probabilities returned as a DataFrame whose columns are the global class
list. This lets the experiment runner, the forecasting engine, and future
models share the exact same harness.

Two kinds of model share the interface:

- **Tabular** models (CatBoost, later MLP/TabNet) read the engineered feature
  columns of the transition rows in ``X`` and ignore ``history``.
- **Sequence** models (RNN/GRU/LSTM, ``uses_history = True``) read the raw
  event history from ``history`` and use ``X`` only for its *index*: the rows
  of ``X`` say at which events a prediction (or a training loss) is wanted.
  This keeps the runner's framing (``min_position``, ``stride``, final and
  test-like rows) identical for both kinds, while the sequence model still
  reads every event from the start of each sequence as context.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SequenceContext:
    """Full event histories that sequence models read.

    ``events`` is the raw event frame (with ``sequence_id`` and
    ``event_index``); ``features`` is the causal feature frame built from it,
    aligned 1:1 on the index (``None`` when not needed). The rows of ``X``
    passed alongside must be a subset of this index.
    """

    events: pd.DataFrame
    features: pd.DataFrame | None = None


class NextEventModel(ABC):
    """Interface for next-event probability models."""

    classes_: list[str]
    # Sequence models need the full event history (see module docstring).
    uses_history: bool = False
    # Suffix of the main file written by ``save``.
    file_suffix: str = ".bin"

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_eval: pd.DataFrame | None = None,
        y_eval: pd.Series | None = None,
        *,
        history: SequenceContext | None = None,
    ) -> "NextEventModel":
        """Fit on transition rows; optional eval rows for early stopping."""

    @abstractmethod
    def predict_proba(
        self, X: pd.DataFrame, *, history: SequenceContext | None = None
    ) -> pd.DataFrame:
        """Class probabilities with columns = ``self.classes_`` and X's index."""

    @staticmethod
    def refit_params(params: dict, best_iteration: int) -> dict:
        """Model params for a refit without an eval set (final training).

        ``best_iteration`` is the 0-based best iteration (tree, epoch, ...)
        found with early stopping; the refit trains for ``best_iteration + 1``.
        """
        raise NotImplementedError

    def predict_log_loss(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        history: SequenceContext | None = None,
    ) -> pd.Series:
        """Per-row cost ``-log p(true class)`` (diagnostic helper)."""
        proba = self.predict_proba(X, history=history)
        p = np.clip(proba.to_numpy(), 1e-15, 1.0)
        col = {cls: i for i, cls in enumerate(self.classes_)}
        idx = y.map(col).to_numpy().astype(int)
        return pd.Series(-np.log(p[np.arange(len(idx)), idx]), index=X.index)
