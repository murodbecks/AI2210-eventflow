"""Tests for eventflow.rollout: prefix split, sampling, diagnostics."""

from itertools import pairwise
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from eventflow.modeling import NextEventModel, PreviousEventModel, make_model
from eventflow.processing import sorted_events
from eventflow.rollout import (
    CONTINUATION_COLUMNS,
    example_table,
    generation_diagnostics,
    rollout,
    split_prefixes,
)

CYCLE = ["A", "B", "C"]


class ChainModel(NextEventModel):
    """Always certain of the next event in the A -> B -> C cycle."""

    def fit(self, histories, eval_histories=None):
        self.classes_ = CYCLE
        return self

    def predict_proba(self, histories):
        nxt = histories["event_type"].map(dict(zip(CYCLE, CYCLE[1:] + CYCLE[:1])))
        proba = np.zeros((len(histories), len(CYCLE)))
        proba[np.arange(len(histories)), nxt.map(CYCLE.index).to_numpy()] = 1.0
        return pd.DataFrame(proba, index=histories.index, columns=CYCLE)


def _cycle_df(n_sequences: int = 3, length: int = 12) -> pd.DataFrame:
    """Deterministic A -> B -> C -> A ... chains (shuffled row order)."""
    rows = [
        {
            "sequence_id": f"S{s}",
            "event_index": t,
            "timestamp": 0.5 * t,
            "event_type": CYCLE[(t + s) % 3],
        }
        for s in range(n_sequences)
        for t in range(length)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)


def _frame(*sequences: str, sample: int = 0) -> pd.DataFrame:
    """A continuation frame from event strings: one sequence per string."""
    return pd.DataFrame(
        [
            {
                "sequence_id": f"S{i}",
                "sample": sample,
                "step": t + 1,
                "event_type": event,
            }
            for i, seq in enumerate(sequences)
            for t, event in enumerate(seq)
        ]
    )


def _text(frame: pd.DataFrame) -> pd.Series:
    """One string per continuation, keyed by (sequence_id, sample)."""
    ordered = frame.sort_values("step")
    return ordered.groupby(["sequence_id", "sample"])["event_type"].apply(" ".join)


def _varieties(frame: pd.DataFrame) -> pd.Series:
    """How many distinct continuations each prefix has."""
    return _text(frame).groupby(level="sequence_id").nunique()


class TestSplitPrefixes:
    def test_every_sequence_keeps_a_prefix_and_steps_real_events(self):
        df = _cycle_df(n_sequences=4, length=30)
        prefixes, real = split_prefixes(df, steps=5, min_history=8, seed=0)
        ids = set(df["sequence_id"])
        assert set(prefixes["sequence_id"]) == set(real["sequence_id"]) == ids
        assert list(prefixes.columns) == list(df.columns)
        assert list(real.columns) == CONTINUATION_COLUMNS
        lengths = prefixes.groupby("sequence_id").size()
        assert lengths.between(8, 30 - 5).all()
        assert (real["sample"] == 0).all()
        assert (real.groupby("sequence_id").size() == 5).all()
        assert sorted(real["step"]) == sorted([1, 2, 3, 4, 5] * 4)

    def test_real_events_are_what_follows_the_prefix(self):
        df = _cycle_df(n_sequences=2, length=30)
        prefixes, real = split_prefixes(df, steps=4, min_history=8, seed=0)
        events, _ = sorted_events(df)
        for sequence_id, part in real.groupby("sequence_id"):
            end = prefixes.loc[
                prefixes["sequence_id"] == sequence_id, "event_index"
            ].max()
            # what really follows the prefix: its next events, in order
            following = events[
                (events["sequence_id"] == sequence_id) & (events["event_index"] > end)
            ].head(len(part))
            assert part.sort_values("step")["event_type"].tolist() == (
                following["event_type"].tolist()
            )

    def test_short_sequences_are_skipped(self):
        df = pd.concat(
            [_cycle_df(1, 30), _cycle_df(1, 10).assign(sequence_id="S9")]
        ).reset_index(drop=True)
        prefixes, real = split_prefixes(df, steps=5, min_history=8, seed=0)
        assert set(prefixes["sequence_id"]) == set(real["sequence_id"]) == {"S0"}

    def test_cuts_depend_on_the_seed(self):
        df = _cycle_df(n_sequences=6, length=40)

        def lengths(seed):
            prefixes = split_prefixes(df, steps=5, min_history=8, seed=seed)[0]
            return prefixes.groupby("sequence_id").size()

        assert not lengths(0).equals(lengths(1))
        assert lengths(0).equals(lengths(0))

    def test_no_usable_sequence_raises(self):
        with pytest.raises(ValueError, match="no sequence has"):
            split_prefixes(_cycle_df(2, 10), steps=5, min_history=8)


class TestRollout:
    def test_one_row_per_generated_event(self):
        df = _cycle_df(n_sequences=3, length=20)
        prefixes, _ = split_prefixes(df, steps=4, min_history=5, seed=0)
        generated = rollout(
            PreviousEventModel().fit(df), prefixes, steps=4, n_samples=3, seed=0
        )
        assert list(generated.columns) == CONTINUATION_COLUMNS
        assert len(generated) == 3 * 3 * 4  # prefixes x samples x steps
        grouped = generated.groupby(["sequence_id", "sample"])
        assert grouped.size().eq(4).all()
        assert grouped["step"].apply(lambda s: s.tolist() == [1, 2, 3, 4]).all()
        assert set(generated["sequence_id"]) == set(prefixes["sequence_id"])
        assert set(generated["sample"]) == {0, 1, 2}
        assert set(generated["event_type"]) <= set(CYCLE)

    def test_a_certain_model_reproduces_the_real_continuations(self):
        """Each step appends what it sampled, and every prefix keeps its own history."""
        df = _cycle_df(n_sequences=3, length=20)
        prefixes, real = split_prefixes(df, steps=6, min_history=5, seed=0)
        generated = rollout(
            ChainModel().fit(df), prefixes, steps=6, n_samples=3, seed=0
        )
        assert _varieties(generated).eq(1).all()  # nothing to sample: all agree
        expected = (
            real.sort_values("step")
            .groupby("sequence_id")["event_type"]
            .apply(" ".join)
        )
        for (sequence_id, _), text in _text(generated).items():
            assert text == expected[sequence_id]

    def test_samples_of_one_prefix_differ(self, event_df):
        """Events are sampled from the distribution, not picked as the most likely."""
        prefixes, _ = split_prefixes(event_df, steps=6, min_history=5, seed=0)
        generated = rollout(
            PreviousEventModel().fit(event_df),
            prefixes,
            steps=6,
            n_samples=3,
            seed=0,
        )
        assert (_varieties(generated) > 1).any()

    def test_inputs_a_generated_event_cannot_feed_are_refused(self, event_df):
        """Reading fields, sensors or times off a generated row would score a
        rollout fed on missing values."""
        prefixes, _ = split_prefixes(event_df, steps=3, min_history=4, seed=0)
        for inputs in (("raw", "lags"), ("lags", "gaps"), ("lags", "history")):
            model = make_model("transformer", inputs=inputs)
            with pytest.raises(
                ValueError, match="a generated event carries only its type"
            ):
                rollout(model, prefixes, steps=3, n_samples=1)

    def test_invalid_counts_raise(self):
        df = _cycle_df()
        prefixes, _ = split_prefixes(df, steps=3, min_history=5, seed=0)
        model = PreviousEventModel().fit(df)
        with pytest.raises(ValueError, match="at least 1"):
            rollout(model, prefixes, steps=0, n_samples=2)
        with pytest.raises(ValueError, match="at least 1"):
            rollout(model, prefixes, steps=3, n_samples=0)

    def test_prefixes_are_left_untouched(self):
        df = _cycle_df()
        prefixes, _ = split_prefixes(df, steps=3, min_history=5, seed=0)
        before = prefixes.copy()
        rollout(PreviousEventModel().fit(df), prefixes, steps=3, n_samples=2, seed=0)
        pd.testing.assert_frame_equal(prefixes, before)

    @pytest.mark.parametrize(
        "name, inputs, small",
        [
            ("transformer", ("lags",), {"d_model": 16, "layers": 1, "heads": 2}),
            ("mlp", ("lags", "window_shares"), {"hidden": (16,)}),
        ],
    )
    def test_deep_models_roll_out_without_sensors(self, event_df, name, inputs, small):
        """A neural model trained on event-only inputs feeds on its own samples."""
        prefixes, _ = split_prefixes(event_df, steps=4, min_history=4, seed=0)
        model = make_model(
            name,
            inputs=inputs,
            n_lags=3,
            skip_first=0,
            epochs=3,
            batch_size=4,
            lr=0.05,
            **small,
        ).fit(event_df)
        generated = rollout(model, prefixes, steps=4, n_samples=2, seed=0)
        assert len(generated) == event_df["sequence_id"].nunique() * 2 * 4
        assert set(generated["event_type"]) <= set(model.classes_)


class TestGenerationDiagnostics:
    PATTERNS: ClassVar[list[str]] = [
        "ABCABCABCABC",
        "BCABCABCABCA",
        "CABCABCABCAB",
    ]

    def test_identical_continuations_score_zero(self):
        frame = _frame(*self.PATTERNS)
        report = generation_diagnostics(frame, frame)
        assert set(report) == {
            "js_marginal",
            "js_bigram",
            "js_trigram",
            "distinct_bigram_generated",
            "distinct_bigram_real",
            "duplicate_rate_generated",
            "duplicate_rate_real",
        }
        for key, value in report.items():
            if key.startswith(("js_", "duplicate_rate")):
                assert value == pytest.approx(0.0, abs=1e-12), key
        assert report["distinct_bigram_generated"] == report["distinct_bigram_real"] > 0

    def test_order_sensitive_diagnostics(self):
        """The same events in another order: the marginal matches, the ordering not."""
        real = _frame(*self.PATTERNS)
        shuffled = _frame("ACBACBACBACB", "CBACBACBACBA", "BACBACBACBAC")
        report = generation_diagnostics(shuffled, real)
        assert report["js_marginal"] == pytest.approx(0.0, abs=1e-12)
        assert report["js_bigram"] > 0.1
        assert report["js_trigram"] > 0.1

    def test_wrong_event_frequencies_show_in_the_marginal(self):
        report = generation_diagnostics(_frame("AAAAAAAAAAAA"), _frame(*self.PATTERNS))
        assert report["js_marginal"] > 0.1

    def test_duplicate_rate(self):
        real = _frame(*self.PATTERNS)
        copied = _frame("ABCABCABCABC", "ABCABCABCABC", "BCABCABCABCA", "CABCABCABCAB")
        report = generation_diagnostics(copied, real)
        assert report["duplicate_rate_generated"] == pytest.approx(0.25)
        assert report["duplicate_rate_real"] == pytest.approx(0.0)

    def test_distinct_bigrams_are_compared_on_equal_counts(self):
        """The share of distinct bigrams shrinks with the corpus: only the first
        sample of every prefix counts, whatever ``n_samples`` is."""
        real = _frame(*self.PATTERNS)
        extra = pd.concat([_frame(*self.PATTERNS, sample=k) for k in (1, 2)])
        report = generation_diagnostics(pd.concat([real, extra]), real)
        assert report["distinct_bigram_generated"] == pytest.approx(
            report["distinct_bigram_real"]
        )
        assert report["duplicate_rate_generated"] == pytest.approx(2 / 3)


def test_example_table_shows_prefix_real_and_samples():
    df = _cycle_df(n_sequences=3, length=20)
    prefixes, real = split_prefixes(df, steps=4, min_history=5, seed=0)
    generated = rollout(ChainModel().fit(df), prefixes, steps=4, n_samples=2, seed=0)
    table = example_table(prefixes, generated, real, n=2, context=3)
    assert list(table.columns) == [
        "sequence_id",
        "prefix",
        "real",
        "generated_0",
        "generated_1",
    ]
    assert len(table) == 2
    for _, row in table.iterrows():
        chain = row["prefix"].split() + row["real"].split()
        assert all(
            CYCLE.index(b) == (CYCLE.index(a) + 1) % 3 for a, b in pairwise(chain)
        )
        assert row["generated_0"] == row["generated_1"] == row["real"]
