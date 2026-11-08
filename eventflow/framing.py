"""Transition framing: turn event histories into supervised next-event rows.

A *transition row* at position ``t`` pairs the causal features of events
``0..t`` (built by :mod:`eventflow.features`) with the target
``event_type[t+1]``. The *final transition* of a sequence (``t = len - 2``,
targeting the last event) is exactly the condition the test set measures, so
it is flagged separately.

A *prediction row* is the last row of a sequence (``t = len - 1``): features
exist but no target — the frame used to score actual test prefixes.
"""

import numpy as np
import pandas as pd


def next_event_type(df: pd.DataFrame) -> pd.Series:
    """``event_type[t+1]`` within each sequence, aligned to ``df``'s rows.

    The last row of every sequence gets NaN (there is no next event).
    """
    codes = pd.factorize(df["sequence_id"], sort=False)[0]
    order = np.lexsort((df["event_index"].to_numpy(), codes))
    ordered = df.iloc[order]

    nxt = ordered["event_type"].groupby(ordered["sequence_id"], sort=False).shift(-1)
    result = pd.Series(np.nan, index=df.index, dtype=object, name="next_event_type")
    result.iloc[order] = nxt.to_numpy()
    return result


def make_transitions(
    features: pd.DataFrame,
    source: pd.DataFrame,
    *,
    sequence_ids: list[str] | None = None,
    min_position: int = 0,
    stride: int = 1,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Slice transition rows out of an aligned (features, source) pair.

    Returns ``(X, y, is_final, sequences)`` where ``is_final`` marks the
    transition into each sequence's last event — the test-like subset used
    for validation scoring.

    Parameters
    ----------
    sequence_ids:
        Restrict to these sequences (None = all). Selection is by membership,
        never by position, so group splits stay leak-safe.
    min_position:
        Drop transitions before this ``event_index`` (warm-up removal).
    stride:
        Keep every ``stride``-th transition (final transitions are always
        kept so validation subsets are stride-independent).
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")

    seq = source["sequence_id"]
    pos = source["event_index"]
    if sequence_ids is not None:
        allowed = set(sequence_ids)
        mask = seq.isin(allowed).to_numpy()
    else:
        mask = np.ones(len(source), dtype=bool)

    lengths = source.groupby("sequence_id")["event_index"].transform("max") + 1
    has_target = pos.to_numpy() < lengths.to_numpy() - 1
    min_pos_ok = pos.to_numpy() >= min_position

    take_final = pos.to_numpy() == lengths.to_numpy() - 2
    stride_ok = (pos.to_numpy() - min_position) % stride == 0
    mask = mask & has_target & min_pos_ok & (stride_ok | take_final)

    X = features.loc[mask]
    y = next_event_type(source).loc[mask].rename("target")
    is_final = pd.Series(take_final[mask], index=X.index, name="is_final")
    sequences = seq.loc[mask].rename("sequence_id")
    return X, y, is_final, sequences


def prediction_rows(
    features: pd.DataFrame,
    source: pd.DataFrame,
    *,
    sequence_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Feature rows for each sequence's final observed event (no target).

    This is the frame used to score test prefixes, which end immediately
    before the event to be predicted.
    """
    seq = source["sequence_id"]
    if sequence_ids is not None:
        allowed = set(sequence_ids)
        sub = source[seq.isin(allowed)]
    else:
        sub = source
    last_positions = sub.groupby("sequence_id")["event_index"].transform("max")
    mask = (sub["event_index"] == last_positions).to_numpy()
    return features.loc[sub.index[mask]]
