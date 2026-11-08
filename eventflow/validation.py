"""Leakage-safe sequence splits and Log Loss reporting.

Splits are always made on ``sequence_id`` (whole histories move together), and
Log Loss is reported consistently: overall, on final transitions only (the
test-like condition), and per class (mean cost of each true class, which
exposes the rare classes that dominate the metric).
"""

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

EPS = 1e-15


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
    """Mean cost ``-log p(true)`` grouped by the true class."""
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
    is_final: pd.Series | None = None,
) -> dict:
    """Overall + final-transition Log Loss plus per-class costs.

    Keys: ``log_loss``, ``log_loss_final``, ``n``, ``n_final``,
    ``per_class_cost`` (dict). ``log_loss_final`` is the number that tracks
    the test condition and should drive model selection.
    """
    report: dict = {
        "log_loss": multiclass_log_loss(y_true, proba, classes),
        "n": len(y_true),
    }
    if is_final is not None:
        final_mask = is_final.to_numpy(dtype=bool)
        report["log_loss_final"] = multiclass_log_loss(
            y_true[final_mask], proba[final_mask], classes
        )
        report["n_final"] = int(final_mask.sum())
    report["per_class_cost"] = per_class_costs(y_true, proba, classes).to_dict()
    return report


def constant_baseline(
    y_train: pd.Series, y_val: pd.Series, classes: list[str]
) -> float:
    """Log Loss of predicting the training marginal for every validation row."""
    marginal = y_train.value_counts(normalize=True).reindex(classes).fillna(0.0)
    marginal = marginal / marginal.sum()
    proba = pd.DataFrame(
        np.tile(marginal.to_numpy(), (len(y_val), 1)),
        columns=classes,
        index=y_val.index,
    )
    return multiclass_log_loss(y_val, proba, classes)


def previous_event_baseline(
    y_true: pd.Series,
    previous_events: pd.Series,
    train_pairs: pd.DataFrame,
    classes: list[str],
) -> float:
    """Smoothed previous-event transition table baseline (~1.81 on test).

    ``train_pairs`` must have columns ``previous`` and ``next`` covering the
    training transitions; ``previous_events`` is aligned with ``y_true``.
    Laplace smoothing keeps rare transitions from producing zero probabilities.
    """
    counts = train_pairs.groupby(["previous", "next"]).size().unstack(fill_value=0.0)
    counts = counts.reindex(index=classes, columns=classes, fill_value=0.0)
    smoothed = counts + 1.0
    conditional = smoothed.div(smoothed.sum(axis=1), axis=0)

    prev_index = previous_events.map(lambda v: v if v in classes else None)
    rows = conditional.reindex(prev_index.fillna("__nan__"))
    fallback = counts.sum(axis=0) / counts.sum(axis=0).sum()
    proba = rows.fillna(pd.Series(fallback, index=classes)).fillna(
        pd.Series(1.0 / len(classes), index=classes)
    )
    proba = proba.div(proba.sum(axis=1), axis=0)
    proba.index = y_true.index
    return multiclass_log_loss(y_true, proba, classes)
