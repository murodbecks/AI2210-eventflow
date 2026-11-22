"""Evaluation library: sequence splits, Log Loss metrics, prediction formats.

Pure helpers — nothing here fits models or loads data. ``main.py`` (the only
entry point that trains) imports these to score validation splits and the
final test set; notebooks can use them directly on any probability frame.

All probability frames share one convention: a DataFrame whose columns are
the class names — one row per scored transition, or one row per predicted
sequence (:func:`predict_next_proba`). ``log_loss_report`` returns three
validation views: ``log_loss`` (the main one: rows with test-length
histories), ``log_loss_last`` (each sequence's final transition), and
``log_loss_all`` (every row).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from eventflow.modeling import NextEventModel
from eventflow.utils import TEST_LABELS_PATH

EPS = 1e-15

# Test prefixes contain 90-250 observed events, so the last observed event of
# a test row sits at event_index >= 89. Validation rows at or past this
# position are "test-like".
TEST_MIN_POSITION = 89


# --- splits ---
def split_sequences(
    sequence_ids: pd.Series, n_val: int, seed: int
) -> tuple[list[str], list[str]]:
    """Randomly hold out ``n_val`` whole sequences; returns (train_ids, val_ids)."""
    unique = pd.unique(sequence_ids)
    if n_val >= len(unique):
        raise ValueError(
            f"n_val={n_val} must be smaller than the number of sequences ({len(unique)})"
        )
    rng = check_random_state(seed)
    val = rng.choice(unique, size=n_val, replace=False)
    train = np.setdiff1d(unique, val)
    return train.tolist(), val.tolist()


# --- metrics ---
def multiclass_log_loss(
    y_true: pd.Series, proba: pd.DataFrame, classes: list[str]
) -> float:
    """Mean ``-log p(true class)`` with clipping; ``proba`` columns = classes."""
    p = proba.reindex(columns=classes).to_numpy()
    p = np.clip(p, EPS, 1.0)
    col = {cls: i for i, cls in enumerate(classes)}
    idx = y_true.map(col).to_numpy()
    if pd.isna(idx).any():
        unknown = set(y_true[pd.isna(idx)]) - set(classes)
        raise ValueError(f"y_true contains classes not in `classes`: {unknown}")
    return float(-np.mean(np.log(p[np.arange(len(idx)), idx.astype(int)])))


def per_class_costs(
    y_true: pd.Series, proba: pd.DataFrame, classes: list[str]
) -> pd.Series:
    """Mean cost ``-log p(true)`` grouped by the true class, worst first."""
    p = np.clip(proba.reindex(columns=classes).to_numpy(), EPS, 1.0)
    col = {cls: i for i, cls in enumerate(classes)}
    idx = y_true.map(col).to_numpy().astype(int)
    costs = -np.log(p[np.arange(len(idx)), idx])
    return (
        pd.Series(costs, index=y_true)
        .groupby(level=0)
        .mean()
        .sort_values(ascending=False)
    )


def log_loss_report(
    y_true: pd.Series,
    proba: pd.DataFrame,
    classes: list[str],
    sequence_ids: pd.Series | np.ndarray | None = None,
    positions: pd.Series | np.ndarray | None = None,
    test_min_position: int = TEST_MIN_POSITION,
) -> dict:
    """Validation Log Loss in three views plus per-class costs.

    Rows with a NaN target (each sequence's last row — no next event) are
    dropped. Views:

    - ``log_loss``: rows whose observed history is at least as long as a
      test prefix (>= ``test_min_position`` events) — the test condition with
      ~100x more rows than the real test set. **The model-selection number.**
    - ``log_loss_last``: only the transitions into each sequence's last
      event — the literal test question, but few rows.
    - ``log_loss_all``: every row, including short early histories (a
      different, harder event mix; reported for completeness).

    The last two require ``sequence_ids`` and ``positions`` (the
    ``event_index`` of each row).
    """
    scored = y_true.notna().to_numpy()
    y = y_true[scored].reset_index(drop=True)
    p = proba[scored].reset_index(drop=True)
    report: dict = {}
    if sequence_ids is not None and positions is not None:
        seq = pd.Series(np.asarray(sequence_ids))[scored].reset_index(drop=True)
        pos = pd.Series(np.asarray(positions))[scored].reset_index(drop=True)
        is_last = pos == (pos.groupby(seq).transform("max") - 1)
        report["log_loss_last"] = multiclass_log_loss(y[is_last], p[is_last], classes)
        report["n_last"] = int(is_last.sum())
    main = (
        np.asarray(positions)[scored] >= test_min_position
        if positions is not None
        else np.ones(len(y), dtype=bool)
    )
    report["log_loss"] = multiclass_log_loss(y[main], p[main], classes)
    report["n"] = int(main.sum())
    if positions is not None:
        report["log_loss_all"] = multiclass_log_loss(y, p, classes)
        report["n_all"] = len(y)
    report["per_class_cost"] = per_class_costs(y, p, classes).to_dict()
    return report


# --- prediction formats ---
def predict_next_proba(model: NextEventModel, histories: pd.DataFrame) -> pd.DataFrame:
    """One probability row per sequence: ``P(next | full observed prefix)``.

    The test-set / submission format: the model scores the last observed
    event of every sequence, and the result is indexed by ``sequence_id``
    with one column per class.
    """
    last = histories["event_index"] == histories.groupby("sequence_id")[
        "event_index"
    ].transform("max")
    sub = histories[last.to_numpy()]
    proba = model.predict_proba(sub)
    proba.index = sub["sequence_id"].to_numpy()
    return proba


def score_test(
    proba: pd.DataFrame, labels_path: str | Path = TEST_LABELS_PATH
) -> float:
    """Final Log Loss of test predictions against the held-out labels.

    **Final evaluation only** — the labels must never influence model
    selection or tuning (project spec hard rule).
    """
    labels = pd.read_csv(labels_path).set_index("sequence_id")["next_event"]
    aligned = proba.reindex(labels.index)
    return multiclass_log_loss(labels, aligned, list(proba.columns))
