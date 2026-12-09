"""Autoregressive rollout: event continuations sampled from a next-event model.

:func:`rollout` starts from real prefixes and repeatedly takes each history's
last-row distribution — ``P(next event | history)``, the test-time prediction
— samples an event, appends it and continues for a fixed number of steps.
:func:`generation_diagnostics` then scores the generated continuations against
the real ones. Nothing here trains a predictor: :mod:`eventflow.main` fits the
generator on its training split.

Continuations are long frames, one row per event::

    sequence_id, sample, step, event_type

``sample`` tells the continuations of one prefix apart (the real one is 0). A
generated row carries only its event, so the generator's ``inputs`` must do
without per-event fields, sensors and timestamps — the reduced event-only
model the project spec allows, e.g. ``("lags", "window_shares", "streaks")``.
"""

from collections import Counter
from itertools import islice

import numpy as np
import pandas as pd

from eventflow.evaluate import TEST_MIN_POSITION, predict_next_proba
from eventflow.modeling import NextEventModel
from eventflow.processing import HISTORY_GROUPS, sorted_events
from eventflow.utils import SEED

CONTINUATION_COLUMNS = ["sequence_id", "sample", "step", "event_type"]
UNAVAILABLE_INPUTS = {
    "raw",
    "sensors",
    "gaps",
    "time_since",
}  # they read fields, readings or times a generated event does not carry


# --- held-out prefixes ---
def split_prefixes(
    histories: pd.DataFrame,
    steps: int,
    *,
    min_history: int = TEST_MIN_POSITION + 1,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Held-out prefixes and the real continuations that follow them.

    Every sequence long enough to keep ``min_history`` events (90: as long as
    a test prefix) and still have ``steps`` events after them gets one cut,
    drawn at random from those positions. Returns ``(prefixes, real)``: the
    rows up to the cut, and the next ``steps`` events of every sequence.
    """
    events, _ = sorted_events(histories)
    rng = np.random.default_rng(seed)
    prefixes, real = [], []
    for _, sequence in events.groupby("sequence_id", sort=False):
        if len(sequence) < min_history + steps:
            continue
        cut = int(rng.integers(min_history, len(sequence) - steps + 1))
        prefixes.append(sequence.iloc[:cut])
        real.append(
            sequence.iloc[cut : cut + steps].assign(sample=0, step=range(1, steps + 1))
        )
    if not real:
        raise ValueError(
            f"no sequence has {min_history} events and {steps} more after them"
        )
    return pd.concat(prefixes), pd.concat(real)[CONTINUATION_COLUMNS]


# --- the rollout ---
def check_rollable(model: NextEventModel) -> None:
    """Refuse a model whose ``inputs`` read something a generated row lacks.

    A generated row carries only its event type (and index), so any input that
    needs per-event fields, sensor readings or timestamps would be fed missing
    values: the rollout would score a model running on garbage.
    """
    inputs = set(getattr(model, "inputs", ()))
    if "history" in inputs:
        inputs |= set(HISTORY_GROUPS)
    if inputs & UNAVAILABLE_INPUTS:
        raise ValueError(
            "a generated event carries only its type: roll out a model without the "
            f"inputs {sorted(inputs & UNAVAILABLE_INPUTS)}"
        )


def rollout(
    model: NextEventModel,
    prefixes: pd.DataFrame,
    *,
    steps: int,
    n_samples: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sample ``n_samples`` continuations of ``steps`` events from every prefix.

    Each step scores the current histories with the model (one last-row
    distribution per prefix) and draws every next event from its own
    distribution. Returns the generated events in the continuation format:
    one row per event, sample by sample, in step order.
    """
    check_rollable(model)
    if steps < 1 or n_samples < 1:
        raise ValueError("steps and n_samples must be at least 1")

    rng = np.random.default_rng(seed)
    end = prefixes.groupby("sequence_id")["event_index"].max()  # where prefixes stop
    generated = []
    for sample in range(n_samples):
        histories = prefixes
        for step in range(1, steps + 1):
            proba = predict_next_proba(model, histories).loc[end.index]
            # renormalized: float32 probabilities miss 1 by more than numpy tolerates
            event = [
                rng.choice(proba.columns, p=row / row.sum())
                for row in proba.to_numpy(dtype=float)
            ]
            new = pd.DataFrame(
                {
                    "sequence_id": end.index,
                    "event_index": end + step,
                    "event_type": event,
                }
            )
            histories = pd.concat(
                [histories, new.reindex(columns=prefixes.columns)], ignore_index=True
            )
            generated.append(new.assign(sample=sample, step=step))
    return pd.concat(generated, ignore_index=True)[CONTINUATION_COLUMNS]


# --- diagnostics ---
def _continuations(frame: pd.DataFrame, sample: int | None = None) -> list[list[str]]:
    """The events of every continuation — one per (prefix, sample) — in sequence
    and step order; only continuation ``sample`` of each prefix when one is given."""
    if sample is not None:
        frame = frame[frame["sample"] == sample]
    ordered = frame.sort_values(["sequence_id", "sample", "step"])
    return [
        list(events)
        for _, events in ordered.groupby(["sequence_id", "sample"], sort=False)[
            "event_type"
        ]
    ]


def _ngrams(sequences: list[list[str]], n: int) -> Counter:
    return Counter(
        tuple(seq[i : i + n]) for seq in sequences for i in range(len(seq) - n + 1)
    )


def _js(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits between two count tables
    (0 = identical, 1 = disjoint)."""
    keys = p.keys() | q.keys()
    x = np.array([p[key] for key in keys], dtype=float)
    y = np.array([q[key] for key in keys], dtype=float)
    x, y = x / x.sum(), y / y.sum()
    mid = (x + y) / 2

    def kl(a):
        return float(np.sum(a[a > 0] * np.log2(a[a > 0] / mid[a > 0])))

    return (kl(x) + kl(y)) / 2


def generation_diagnostics(
    generated: pd.DataFrame, real: pd.DataFrame
) -> dict[str, float]:
    """Score generated continuations against the real ones (continuation format).

    - ``js_marginal``, ``js_bigram``, ``js_trigram``: Jensen-Shannon divergence
      in bits between the event, bigram and trigram frequencies — how realistic
      the event counts are, the local ordering, and the ordering one step
      longer.
    - ``distinct_bigram_*``: diversity. The share of bigrams that are distinct,
      over as many generated continuations as real ones (the share shrinks as
      a corpus grows).
    - ``duplicate_rate_*``: the share of continuations equal to another one.
    """
    mine, theirs = _continuations(generated), _continuations(real)
    longest = min(map(len, theirs))
    report = {
        f"js_{name}": _js(_ngrams(mine, n), _ngrams(theirs, n))
        for name, n in (("marginal", 1), ("bigram", 2), ("trigram", 3))
        if n <= longest
    }
    for tag, sequences in (
        ("generated", _continuations(generated, sample=0)),
        ("real", theirs),
    ):
        bigrams = _ngrams(sequences, 2)
        if bigrams:
            report[f"distinct_bigram_{tag}"] = len(bigrams) / sum(bigrams.values())
    for tag, sequences in (("generated", mine), ("real", theirs)):
        report[f"duplicate_rate_{tag}"] = 1 - len({tuple(s) for s in sequences}) / len(
            sequences
        )
    return report


def example_table(
    prefixes: pd.DataFrame,
    generated: pd.DataFrame,
    real: pd.DataFrame,
    n: int = 8,
    context: int = 10,
) -> pd.DataFrame:
    """Up to ``n`` prefixes as text: their last ``context`` events, the real
    continuation, and the generated ones beside it (one column per sample)."""
    events, _ = sorted_events(prefixes)
    rows = []
    for sequence_id, prefix in islice(
        events.groupby("sequence_id", sort=False)["event_type"], n
    ):
        mine = generated[generated["sequence_id"] == sequence_id]
        theirs = real[real["sequence_id"] == sequence_id]
        row = {
            "sequence_id": sequence_id,
            "prefix": " ".join(prefix.tail(context)),
            "real": " ".join(theirs.sort_values("step")["event_type"]),
        }
        for sample, part in mine.sort_values("step").groupby("sample"):
            row[f"generated_{sample}"] = " ".join(part["event_type"])
        rows.append(row)
    return pd.DataFrame(rows)
