"""Leakage-safe sequence splits and Log Loss reporting.

Splits are always made on ``sequence_id`` (whole histories move together), and
Log Loss is reported consistently: overall, on final transitions only, on
test-like rows (history at least as long as a test prefix), and per class
(mean cost of each true class, which exposes the rare classes that dominate
the metric). Error-analysis helpers break the loss down by position and
tabulate confusions.
"""

import itertools

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

EPS = 1e-15

# Test prefixes contain 90-250 observed events, so the last observed event of a
# test row sits at event_index >= 89. Validation rows at or past this position
# are "test-like".
TEST_MIN_POSITION = 89

# Bucket edges (by event_index of the last observed event) for loss_by_position.
POSITION_BUCKETS: tuple[int, ...] = (0, 50, 89, 150, 250)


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
    positions: pd.Series | None = None,
    test_min_position: int = TEST_MIN_POSITION,
) -> dict:
    """Overall, final-transition and test-like Log Loss plus per-class costs.

    Keys: ``log_loss``, ``n``, ``per_class_cost`` (dict), and when given
    ``is_final``: ``log_loss_final`` / ``n_final``; when given ``positions``
    (the ``event_index`` of the last observed event of each row):
    ``log_loss_test_like`` / ``n_test_like``.

    ``log_loss_test_like`` scores every row whose observed history is as long
    as a test prefix (>= 90 events). It matches the test condition like
    ``log_loss_final`` does, but has ~100x more rows, so it is the number that
    should drive model selection.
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
    if positions is not None:
        like_mask = positions.to_numpy() >= test_min_position
        if like_mask.any():
            report["log_loss_test_like"] = multiclass_log_loss(
                y_true[like_mask], proba[like_mask], classes
            )
        report["n_test_like"] = int(like_mask.sum())
    report["per_class_cost"] = per_class_costs(y_true, proba, classes).to_dict()
    return report


def loss_by_position(
    y_true: pd.Series,
    proba: pd.DataFrame,
    classes: list[str],
    positions: pd.Series,
    edges: tuple[int, ...] = POSITION_BUCKETS,
) -> pd.DataFrame:
    """Log Loss per bucket of observed-history position (error analysis).

    Bucket ``"a-b"`` holds rows with ``a <= position < b``; the last bucket is
    open-ended (``"a+"``). Empty buckets are dropped.
    """
    pos = positions.to_numpy()
    bounds = list(edges) + [np.inf]
    rows = []
    for lo, hi in itertools.pairwise(bounds):
        mask = (pos >= lo) & (pos < hi)
        if not mask.any():
            continue
        label = f"{lo}+" if np.isinf(hi) else f"{lo}-{int(hi) - 1}"
        rows.append(
            {
                "positions": label,
                "n": int(mask.sum()),
                "log_loss": multiclass_log_loss(y_true[mask], proba[mask], classes),
            }
        )
    return pd.DataFrame(rows)


def confusion_counts(
    y_true: pd.Series, proba: pd.DataFrame, classes: list[str]
) -> pd.DataFrame:
    """Counts of (true class, argmax predicted class); rows = true classes."""
    predicted = proba.reindex(columns=classes).to_numpy().argmax(axis=1)
    pred_labels = pd.Categorical(np.asarray(classes)[predicted], categories=classes)
    true_labels = pd.Categorical(y_true.to_numpy(), categories=classes)
    table = pd.crosstab(true_labels, pred_labels, dropna=False)
    table.index.name, table.columns.name = "true", "predicted"
    return table.reindex(index=classes, columns=classes, fill_value=0)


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
