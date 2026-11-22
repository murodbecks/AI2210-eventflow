"""Recursive multi-step rollout for next-event models.

How a rollout works
-------------------
The model is always a *next-event* classifier. Starting from a real prefix,
we repeatedly (1) rebuild causal features on the current history, (2) take
each sequence's last row, (3) predict the next-event distribution, (4) sample
from it (temperature-controlled), and (5) append a **synthetic ("hollow")
row** that carries only:

- ``event_type`` — the sample itself
- ``timestamp`` — previous timestamp + a gap drawn from the empirical
  per-event-type gap distribution of the training data
- ``subsystem`` — the deterministic mapping from ``event_type`` (verified
  against training data; falls back to the conditional mode)
- ``severity`` — a draw from the empirical ``P(severity | event_type)``
- ``shift_code`` / ``operator_group`` / ``device_family`` /
  ``firmware_channel`` — carried forward from the last real event

Sensor columns are **never** generated: synthetic rows carry NaN, the sensors
feature group degrades gracefully (rolling stats over available values +
``n_real_w{W}`` counts), and the reduced (event/time-only) feature config
avoids them entirely. One feature implementation is shared between training
and rollout, so there is no train/serve skew.

All sequences advance in lockstep so each horizon step costs a single batched
``predict_proba`` call.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from eventflow.config import FeatureConfig
from eventflow.features import SENSOR_COLUMNS, build_features
from eventflow.models.base import NextEventModel, SequenceContext
from eventflow.validation import EPS

CONTEXT_COLUMNS = ("severity", "shift_code", "operator_group")
SYSTEM_COLUMNS = ("device_family", "firmware_channel")
MAX_GAP_SAMPLES_PER_CLASS = 20_000


class EventSynthesizer:
    """Empirical distributions for the fields of a generated event."""

    def __init__(
        self,
        gap_samples: dict[str, np.ndarray],
        severity_probs: dict[str, pd.Series],
        subsystem_map: dict[str, str],
    ):
        self.gap_samples = gap_samples
        self.severity_probs = severity_probs
        self.subsystem_map = subsystem_map

    @classmethod
    def from_train_df(cls, train_df: pd.DataFrame, seed: int = 0) -> "EventSynthesizer":
        rng = np.random.default_rng(seed)
        df = train_df.sort_values(["sequence_id", "event_index"]).copy()
        df["gap"] = df.groupby("sequence_id")["timestamp"].diff()

        gap_samples: dict[str, np.ndarray] = {}
        for event_type, group in df[df["gap"].notna()].groupby("event_type"):
            values = group["gap"].to_numpy()
            if len(values) > MAX_GAP_SAMPLES_PER_CLASS:
                values = rng.choice(values, MAX_GAP_SAMPLES_PER_CLASS, replace=False)
            gap_samples[str(event_type)] = values

        severity_probs = {
            str(event_type): group.value_counts(normalize=True)
            for event_type, group in df.groupby("event_type")["severity"]
        }

        subsystem_map = {}
        for event_type, group in df.groupby("event_type")["subsystem"]:
            values = group.dropna()
            if values.nunique() != 1:
                # Not deterministic — fall back to the conditional mode.
                subsystem_map[str(event_type)] = str(values.mode().iloc[0])
            else:
                subsystem_map[str(event_type)] = str(values.iloc[0])
        return cls(gap_samples, severity_probs, subsystem_map)

    def draw_gap(self, event_type: str, rng: np.random.Generator) -> float:
        samples = self.gap_samples.get(event_type)
        if samples is None or len(samples) == 0:
            return float(rng.gamma(1.5, 2.0))  # weakly informative fallback
        return float(rng.choice(samples))

    def draw_severity(self, event_type: str, rng: np.random.Generator):
        probs = self.severity_probs.get(event_type)
        if probs is None or probs.empty:
            return np.nan
        return probs.index[rng.choice(len(probs), p=probs.to_numpy())]

    def synthesize_row(
        self, previous: pd.Series, event_type: str, rng: np.random.Generator
    ) -> dict:
        row = {
            "sequence_id": previous["sequence_id"],
            "event_index": int(previous["event_index"]) + 1,
            "timestamp": float(previous["timestamp"]) + self.draw_gap(event_type, rng),
            "event_type": event_type,
            "subsystem": self.subsystem_map.get(event_type),
            "is_synthetic": True,
        }
        for column in CONTEXT_COLUMNS + SYSTEM_COLUMNS:
            row[column] = previous.get(column, np.nan)
        row["severity"] = self.draw_severity(event_type, rng)
        for column in SENSOR_COLUMNS:
            row[column] = np.nan
        return row


class RecursiveForecaster:
    """Batched recursive rollout of a fitted :class:`NextEventModel`."""

    def __init__(
        self,
        model: NextEventModel,
        feature_config: FeatureConfig,
        synthesizer: EventSynthesizer,
    ):
        self.model = model
        self.feature_config = feature_config
        self.synthesizer = synthesizer

    def rollout(
        self,
        prefixes: pd.DataFrame,
        *,
        horizon: int,
        n_samples: int = 1,
        temperature: float = 1.0,
        strategy: str = "sample",
        actual: pd.DataFrame | None = None,
        seed: int = 0,
    ) -> dict:
        """Roll every prefix forward ``horizon`` steps, ``n_samples`` times.

        Parameters
        ----------
        prefixes:
            Event rows (possibly several sequences) to continue. Each is
            replicated ``n_samples`` times with suffixed ids
            (``{sid}::s{j}``), so samples stay independent.
        actual:
            Optional ground-truth continuation with the same columns as
            ``prefixes`` (sequence_id, event_index, timestamp, event_type).
            When given, the per-horizon Log Loss of the model's predictive
            distribution against the real event is recorded — a closed-loop
            degradation curve, not a score of the sampled path.

        Returns a dict with ``paths`` (generated events), ``per_horizon_ll``
        (list over horizons, when ``actual`` given) and ``n_rollouts``.
        """
        if strategy not in ("sample", "greedy"):
            raise ValueError(f"Unknown strategy: {strategy}")
        rng = np.random.default_rng(seed)

        # Replicate prefixes per sample.
        frames = []
        sample_of: dict[str, tuple[str, int]] = {}
        for j in range(n_samples):
            copy = prefixes.copy()
            copy["sequence_id"] = copy["sequence_id"].astype(str) + f"::s{j}"
            frames.append(copy)
        history = pd.concat(frames, ignore_index=True)
        for sid in prefixes["sequence_id"].astype(str).unique():
            for j in range(n_samples):
                sample_of[f"{sid}::s{j}"] = (sid, j)
        history["is_synthetic"] = False

        actual_lookup: dict[tuple[str, int], str] = {}
        if actual is not None:
            for row in actual.itertuples():
                actual_lookup[(str(row.sequence_id), int(row.event_index))] = (
                    row.event_type
                )

        generated_rows = []
        per_step_ll = np.full(horizon, np.nan)
        per_step_count = np.zeros(horizon)

        # Ground-truth positions: the first generated event for a base
        # sequence sits right after its prefix's last observed event_index.
        start_pos = {
            str(base): int(group["event_index"].max()) + 1
            for base, group in prefixes.groupby("sequence_id")
        }

        for step in range(horizon):
            features = build_features(history, self.feature_config)
            last_pos = history.groupby("sequence_id")["event_index"].transform("max")
            last_rows = history[last_pos == history["event_index"]]
            X_last = features.loc[last_rows.index]

            if getattr(self.model, "uses_history", False):
                proba = self.model.predict_proba(
                    X_last, history=SequenceContext(history, features)
                )
            else:
                proba = self.model.predict_proba(X_last)
            p = proba.to_numpy().copy()
            if temperature != 1.0:
                p = np.clip(p, EPS, None) ** (1.0 / temperature)
                p = p / p.sum(axis=1, keepdims=True)

            classes = np.array(proba.columns, dtype=object)
            if strategy == "greedy":
                draws = p.argmax(axis=1)
            else:
                draws = [rng.choice(len(classes), p=row / row.sum()) for row in p]
            next_events = classes[draws]

            # Closed-loop Log Loss against the real continuation, computed on
            # the *distribution* (before sampling noise), per horizon.
            if actual_lookup:
                base_ids = last_rows["sequence_id"].str.split("::").str[0].to_numpy()
                ll = np.full(len(last_rows), np.nan)
                for i, base in enumerate(base_ids):
                    truth = actual_lookup.get((str(base), start_pos[str(base)] + step))
                    if truth is not None:
                        col = proba.columns.get_loc(truth)
                        ll[i] = -np.log(max(p[i, col], EPS))
                valid = ~np.isnan(ll)
                per_step_ll[step] = np.nanmean(ll[valid]) if valid.any() else np.nan
                per_step_count[step] = valid.sum()

            new_rows = []
            for (_, prev), event in zip(last_rows.iterrows(), next_events):
                new_rows.append(self.synthesizer.synthesize_row(prev, str(event), rng))
            history = pd.concat([history, pd.DataFrame(new_rows)], ignore_index=True)
            generated_rows.extend(new_rows)

        paths = pd.DataFrame(generated_rows)
        paths["horizon"] = paths.groupby("sequence_id").cumcount() + 1
        paths["base_sequence"] = paths["sequence_id"].str.split("::").str[0]
        return {
            "paths": paths,
            "per_horizon_ll": per_step_ll.tolist(),
            "per_horizon_n": per_step_count.tolist(),
            "n_rollouts": len(sample_of),
        }


def _flatten_ngrams(sequences: list[list[str]], n: int) -> list[tuple[str, ...]]:
    grams: list[tuple[str, ...]] = []
    for seq in sequences:
        for i in range(len(seq) - n + 1):
            grams.append(tuple(seq[i : i + n]))
    return grams


def _ngram_distribution(sequences: list[list[str]], n: int) -> np.ndarray:
    counts: dict[tuple[str, ...], int] = {}
    for gram in _flatten_ngrams(sequences, n):
        counts[gram] = counts.get(gram, 0) + 1
    if not counts:
        return np.array([])
    total = sum(counts.values())
    return np.array(list(counts.values())) / total


def _js_distance(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) == 0 and len(q) == 0:
        return 0.0
    if len(p) == 0 or len(q) == 0:
        return 1.0
    size = max(len(p), len(q))
    p = np.pad(p, (0, size - len(p)))
    q = np.pad(q, (0, size - len(q)))
    return float(jensenshannon(p, q, base=2))


def rollout_metrics(generated: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """Generative diagnostics comparing rollouts with real continuations.

    At least one ordering-sensitive metric is included (bigram/trigram JS);
    ``unique_*`` measure diversity and ``duplicate_path_rate`` memorization.
    All JS figures are Jensen–Shannon *distances* in [0, 1] (base-2 log).
    """
    gen_seqs = [
        list(group.sort_values("horizon")["event_type"])
        for _, group in generated.groupby(["base_sequence", "sequence_id"])
    ]
    act_seqs = [
        list(group.sort_values("event_index")["event_type"])
        for _, group in actual.groupby("sequence_id")
    ]

    def marginal(seqs: list[list[str]]) -> np.ndarray:
        flat = [event for seq in seqs for event in seq]
        counts = pd.Series(flat).value_counts(normalize=True)
        return counts.to_numpy()

    metrics = {
        "js_marginal": _js_distance(marginal(gen_seqs), marginal(act_seqs)),
        "js_bigram": _js_distance(
            _ngram_distribution(gen_seqs, 2), _ngram_distribution(act_seqs, 2)
        ),
        "js_trigram": _js_distance(
            _ngram_distribution(gen_seqs, 3), _ngram_distribution(act_seqs, 3)
        ),
    }

    bigrams = _flatten_ngrams(gen_seqs, 2)
    metrics["unique_bigram_ratio"] = (
        len(set(bigrams)) / len(bigrams) if bigrams else np.nan
    )

    n_samples = generated.groupby("base_sequence")["sequence_id"].nunique()
    n_unique_paths = generated.groupby("base_sequence").apply(
        lambda g: (
            g.groupby("sequence_id")["event_type"].apply(lambda s: tuple(s)).nunique()
        )
    )
    metrics["unique_path_ratio"] = float(
        (n_unique_paths / n_samples).replace([np.inf], np.nan).mean()
    )
    metrics["duplicate_path_rate"] = float(
        (1.0 - n_unique_paths / n_samples).replace([np.inf], np.nan).mean()
    )
    return metrics


def rollout_evaluation(
    df: pd.DataFrame,
    model: NextEventModel,
    feature_config: FeatureConfig,
    synthesizer: EventSynthesizer,
    *,
    sequence_ids: list[str],
    horizon: int = 20,
    n_samples: int = 3,
    temperature: float = 1.0,
    max_prefixes: int | None = None,
    seed: int = 0,
) -> dict:
    """Truncate validation sequences and roll them out against ground truth.

    Each sequence is cut at ``len - horizon - 1`` so exactly ``horizon`` real
    future events are known; the prefix is the rest. Returns rollout results
    plus :func:`rollout_metrics` against the held-out continuations.
    """
    rng = np.random.default_rng(seed)
    sub = df[df["sequence_id"].isin(sequence_ids)]
    ids = list(sub["sequence_id"].unique())
    if max_prefixes is not None and max_prefixes < len(ids):
        ids = list(rng.choice(ids, size=max_prefixes, replace=False))
        sub = sub[sub["sequence_id"].isin(ids)]

    prefixes = []
    actuals = []
    for sid, group in sub.groupby("sequence_id"):
        group = group.sort_values("event_index")
        cutoff = len(group) - horizon - 1  # keep exactly `horizon` future events
        if cutoff < 1:
            continue
        prefix = group.iloc[: cutoff + 1].copy()
        actual = group.iloc[cutoff + 1 : cutoff + 1 + horizon][
            ["sequence_id", "event_index", "timestamp", "event_type"]
        ].copy()
        prefixes.append(prefix)
        actuals.append(actual)
    prefixes_df = pd.concat(prefixes, ignore_index=True)
    actual_df = pd.concat(actuals, ignore_index=True)

    forecaster = RecursiveForecaster(model, feature_config, synthesizer)
    result = forecaster.rollout(
        prefixes_df,
        horizon=horizon,
        n_samples=n_samples,
        temperature=temperature,
        actual=actual_df,
        seed=seed,
    )
    result["metrics"] = rollout_metrics(result["paths"], actual_df)
    result["actual"] = actual_df
    return result
