"""Autoregressive recurrent next-event models (vanilla RNN, GRU, LSTM).

How it works
------------
A unidirectional recurrent network reads a sequence's events one at a time.
Its output at event ``t`` depends on events ``0..t`` only, so a *single*
forward pass over a whole sequence yields a causal next-event distribution
at every position. Sequences are short (<= 250 events), so they are always
read whole — no truncation, no sliding windows.

- **Training** is many-to-many: one pass per sequence, cross-entropy at every
  event that is a transition row of ``X`` (the runner's ``min_position`` /
  ``stride`` selection), ignored elsewhere. Events before ``min_position``
  are still *read* as context; they just carry no loss.
- **Prediction** gathers the softmax at the requested rows of ``X``.

Inputs per event (:class:`EventTensorizer`, fitted on training rows only):

- embeddings of ``event_type`` and the categorical context columns
  (id 0 = padding, id 1 = unknown category),
- ``log1p`` of the gap since the previous event and of the elapsed time since
  the sequence start (standardized), and the position ``t / 250``,
- standardized sensor readings with NaN set to 0 plus a per-sensor missing
  flag — so sensor-dropout training and hollow rollout rows work,
- optionally (``use_features=True``, the "hybrid" mode) the numeric columns
  of the causal engineered feature frame, signed-log + standardized, with a
  missing flag for every column that can be NaN.

Log Loss is a proper scoring rule, so training uses the plain cross-entropy:
no class weights, no label smoothing, no temperature calibration.
"""

import copy
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from eventflow.features import SENSOR_COLUMNS
from eventflow.models.base import NextEventModel, SequenceContext
from eventflow.utils import SEED, gpu_allocated, resolve_thread_count

logger = logging.getLogger(__name__)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "event_type",
    "subsystem",
    "severity",
    "shift_code",
    "operator_group",
    "device_family",
    "firmware_channel",
)
PAD_ID, UNKNOWN_ID = 0, 1
MISSING_CATEGORY = "__MISSING__"
# Normalizer for the position input (longest training sequence is 250).
POSITION_SCALE = 250.0
IGNORE_TARGET = -100

DEFAULT_PARAMS: dict = {
    "cell": "rnn",  # "rnn" (tanh) | "gru" | "lstm"
    "hidden_size": 128,
    "num_layers": 2,
    "emb_dim": 16,
    "dropout": 0.2,
    "use_features": False,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 64,
    # Horizon of the cosine LR schedule and cap on training epochs.
    "max_epochs": 40,
    # Early stopping: epochs without eval improvement before stopping
    # (only used when an eval set is passed to fit).
    "patience": 5,
    # Train exactly this many epochs (no early stopping). Set by
    # refit_params for the final refit; the LR schedule still spans
    # max_epochs, so the first n epochs match the early-stopped run.
    "n_epochs": None,
    "grad_clip": 1.0,
    "random_seed": SEED,
    "device": "auto",  # "auto" | "cpu" | "cuda"
    "thread_count": -1,
}


def resolve_device(device: str) -> torch.device:
    """``"auto"`` -> CUDA when an *allocated* GPU is visible, else CPU."""
    if device != "auto":
        return torch.device(device)
    if gpu_allocated() and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Tensorizer: event frames -> flat numeric arrays
# --------------------------------------------------------------------------


@dataclass
class EncodedSequences:
    """Events of several sequences as flat arrays, sequences back to back.

    Row ``offsets[i] + t`` holds event ``t`` of sequence ``sequence_ids[i]``.
    One extra all-zero row at the end (index ``n_events``) is the padding row
    that batch index matrices point to past a sequence's end.
    """

    sequence_ids: list[str]
    cats: np.ndarray  # (n_events + 1, n_categorical) int64
    nums: np.ndarray  # (n_events + 1, n_numeric) float32
    offsets: np.ndarray  # (n_sequences,) int64
    lengths: np.ndarray  # (n_sequences,) int64
    flat_pos: pd.Series  # source-frame index -> flat row

    @property
    def n_events(self) -> int:
        return len(self.cats) - 1

    def batch_index(self, seq_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(index matrix (B, T), lengths (B,))`` for the given sequences."""
        lengths = self.lengths[seq_positions]
        steps = np.arange(int(lengths.max()))
        index = self.offsets[seq_positions][:, None] + steps[None, :]
        index[steps[None, :] >= lengths[:, None]] = self.n_events
        return index, lengths


def _category_strings(values: pd.Series) -> pd.Series:
    return values.astype("string").fillna(MISSING_CATEGORY).astype(str)


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def _safe_std(values: np.ndarray) -> np.ndarray:
    std = np.nanstd(values, axis=0)
    return np.where((std > 1e-8) & np.isfinite(std), std, 1.0)


class EventTensorizer:
    """Encodes event histories as model inputs; fitted on training rows only."""

    def __init__(self, use_features: bool = False):
        self.use_features = use_features
        self.vocabularies: dict[str, dict[str, int]] = {}
        self.sensor_columns: list[str] = []
        self.stats: dict[str, list[float]] = {}
        self.feature_columns: list[str] = []
        self.feature_mask_columns: list[str] = []

    # -- shared plumbing ---------------------------------------------------

    @staticmethod
    def _ordered_events(
        context: SequenceContext, sequence_ids: list[str]
    ) -> pd.DataFrame:
        events = context.events
        events = events[events["sequence_id"].isin(set(sequence_ids))]
        codes = pd.Categorical(events["sequence_id"], categories=sequence_ids).codes
        order = np.lexsort((events["event_index"].to_numpy(), codes))
        return events.iloc[order]

    @staticmethod
    def _time_inputs(events: pd.DataFrame) -> np.ndarray:
        """``log1p(gap)``, ``log1p(elapsed)`` per event (``events`` ordered)."""
        by_seq = events.groupby("sequence_id", sort=False)["timestamp"]
        gap = by_seq.diff().fillna(0.0).clip(lower=0.0).to_numpy()
        elapsed = (events["timestamp"] - by_seq.transform("first")).clip(lower=0.0)
        return np.column_stack([np.log1p(gap), np.log1p(elapsed.to_numpy())])

    def _raw_features(self, context: SequenceContext, index: pd.Index) -> np.ndarray:
        if context.features is None:
            raise ValueError("use_features=True needs history.features.")
        frame = context.features.loc[index, self.feature_columns]
        values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
        values[~np.isfinite(values)] = np.nan
        return _signed_log(values)

    # -- fit / transform ---------------------------------------------------

    def fit(self, context: SequenceContext, sequence_ids: list[str]) -> "EventTensorizer":
        events = self._ordered_events(context, sequence_ids)
        for column in CATEGORICAL_COLUMNS:
            values = sorted(_category_strings(events[column]).unique())
            self.vocabularies[column] = {
                v: i + UNKNOWN_ID + 1 for i, v in enumerate(values)
            }

        times = self._time_inputs(events)
        self.stats["time_mean"] = np.mean(times, axis=0).tolist()
        self.stats["time_std"] = _safe_std(times).tolist()

        self.sensor_columns = [c for c in SENSOR_COLUMNS if c in events.columns]
        sensors = events[self.sensor_columns].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            self.stats["sensor_mean"] = np.nan_to_num(
                np.nanmean(sensors, axis=0)
            ).tolist()
        self.stats["sensor_std"] = _safe_std(sensors).tolist()

        if self.use_features:
            if context.features is None:
                raise ValueError("use_features=True needs history.features.")
            numeric = context.features.select_dtypes(include=["number", "bool"])
            self.feature_columns = list(numeric.columns)
            raw = self._raw_features(context, events.index)
            with np.errstate(all="ignore"):
                self.stats["feature_mean"] = np.nan_to_num(
                    np.nanmean(raw, axis=0)
                ).tolist()
            self.stats["feature_std"] = _safe_std(raw).tolist()
            has_nan = np.isnan(raw).any(axis=0)
            self.feature_mask_columns = [
                c for c, flag in zip(self.feature_columns, has_nan) if flag
            ]
        return self

    @property
    def cardinalities(self) -> list[int]:
        """Embedding table sizes (padding + unknown + known categories)."""
        return [len(self.vocabularies[c]) + UNKNOWN_ID + 1 for c in CATEGORICAL_COLUMNS]

    @property
    def n_numeric(self) -> int:
        n = 3 + 2 * len(self.sensor_columns)  # times, position, sensors+flags
        if self.use_features:
            n += len(self.feature_columns) + len(self.feature_mask_columns)
        return n

    def transform(
        self, context: SequenceContext, sequence_ids: list[str]
    ) -> EncodedSequences:
        events = self._ordered_events(context, sequence_ids)
        present = set(events["sequence_id"].unique())
        missing = [s for s in sequence_ids if s not in present]
        if missing:
            raise KeyError(f"{len(missing)} sequences not in history, e.g. {missing[:3]}")

        cats = np.column_stack(
            [
                _category_strings(events[column])
                .map(self.vocabularies[column])
                .fillna(UNKNOWN_ID)
                .to_numpy(dtype=np.int64)
                for column in CATEGORICAL_COLUMNS
            ]
        )

        times = (self._time_inputs(events) - self.stats["time_mean"]) / self.stats[
            "time_std"
        ]
        steps = events.groupby("sequence_id", sort=False).cumcount().to_numpy()
        position = steps[:, None] / POSITION_SCALE

        sensors = events[self.sensor_columns].to_numpy(dtype=np.float64)
        sensor_missing = np.isnan(sensors)
        sensors = (sensors - self.stats["sensor_mean"]) / self.stats["sensor_std"]
        sensors[sensor_missing] = 0.0
        blocks = [times, position, sensors, sensor_missing.astype(np.float64)]

        if self.use_features:
            raw = self._raw_features(context, events.index)
            raw_missing = np.isnan(raw)
            scaled = (raw - self.stats["feature_mean"]) / self.stats["feature_std"]
            scaled[raw_missing] = 0.0
            mask_idx = [self.feature_columns.index(c) for c in self.feature_mask_columns]
            blocks += [scaled, raw_missing[:, mask_idx].astype(np.float64)]

        nums = np.concatenate(blocks, axis=1).astype(np.float32)
        lengths = (
            events.groupby("sequence_id", sort=False)
            .size()
            .reindex(sequence_ids)
            .to_numpy(dtype=np.int64)
        )
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        pad_cat = np.full((1, cats.shape[1]), PAD_ID, dtype=np.int64)
        pad_num = np.zeros((1, nums.shape[1]), dtype=np.float32)
        return EncodedSequences(
            sequence_ids=list(sequence_ids),
            cats=np.vstack([cats, pad_cat]),
            nums=np.vstack([nums, pad_num]),
            offsets=offsets,
            lengths=lengths,
            flat_pos=pd.Series(np.arange(len(events)), index=events.index),
        )

    # -- persistence -------------------------------------------------------

    def state(self) -> dict:
        return {
            "use_features": self.use_features,
            "vocabularies": self.vocabularies,
            "sensor_columns": self.sensor_columns,
            "stats": self.stats,
            "feature_columns": self.feature_columns,
            "feature_mask_columns": self.feature_mask_columns,
        }

    @classmethod
    def from_state(cls, state: dict) -> "EventTensorizer":
        tensorizer = cls(use_features=state["use_features"])
        tensorizer.vocabularies = state["vocabularies"]
        tensorizer.sensor_columns = list(state["sensor_columns"])
        tensorizer.stats = state["stats"]
        tensorizer.feature_columns = list(state["feature_columns"])
        tensorizer.feature_mask_columns = list(state["feature_mask_columns"])
        return tensorizer


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

RECURRENT_CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class RecurrentNet(nn.Module):
    """Embeddings + numerics -> projection -> unidirectional RNN -> class logits."""

    def __init__(
        self,
        cardinalities: list[int],
        n_numeric: int,
        n_classes: int,
        *,
        cell: str = "rnn",
        emb_dim: int = 16,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        if cell not in RECURRENT_CELLS:
            raise ValueError(f"Unknown cell {cell!r}; choose from {list(RECURRENT_CELLS)}")
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, min(emb_dim, card), padding_idx=PAD_ID)
            for card in cardinalities
        )
        in_dim = sum(e.embedding_dim for e in self.embeddings) + n_numeric
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_size), nn.GELU(), nn.Dropout(dropout)
        )
        rnn_kwargs = {
            "input_size": hidden_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "batch_first": True,
            "dropout": dropout if num_layers > 1 else 0.0,
        }
        if cell == "rnn":
            rnn_kwargs["nonlinearity"] = "tanh"
        self.rnn = RECURRENT_CELLS[cell](**rnn_kwargs)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Dropout(dropout), nn.Linear(hidden_size, n_classes)
        )

    def forward(
        self, cats: torch.Tensor, nums: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Logits ``(B, T, n_classes)``; output at ``t`` sees events ``<= t``."""
        embedded = [emb(cats[..., i]) for i, emb in enumerate(self.embeddings)]
        x = self.input_proj(torch.cat([*embedded, nums], dim=-1))
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=cats.shape[1])
        return self.head(out)


# --------------------------------------------------------------------------
# NextEventModel wrapper
# --------------------------------------------------------------------------


def _cosine_with_warmup(total_steps: int, warmup_steps: int, floor: float = 0.05):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


class _DeviceData:
    """Encoded sequences (+ optional targets) moved to the training device."""

    def __init__(
        self,
        encoded: EncodedSequences,
        device: torch.device,
        targets: np.ndarray | None = None,
    ):
        self.encoded = encoded
        self.device = device
        self.cats = torch.from_numpy(encoded.cats).to(device)
        self.nums = torch.from_numpy(encoded.nums).to(device)
        self.targets = None if targets is None else torch.from_numpy(targets).to(device)

    def batch(self, seq_positions: np.ndarray):
        index, lengths = self.encoded.batch_index(seq_positions)
        index_t = torch.from_numpy(index).to(self.device)
        lengths_t = torch.from_numpy(lengths)
        targets = None if self.targets is None else self.targets[index_t]
        return self.cats[index_t], self.nums[index_t], lengths_t, index_t, targets


class RecurrentNextEvent(NextEventModel):
    """Autoregressive RNN/GRU/LSTM next-event classifier (see module docstring)."""

    uses_history = True
    file_suffix = ".pt"

    def __init__(self, **params):
        unknown = set(params) - set(DEFAULT_PARAMS)
        if unknown:
            raise TypeError(f"Unknown RecurrentNextEvent params: {sorted(unknown)}")
        self.params = DEFAULT_PARAMS | params
        self.classes_: list[str] = []
        self.tensorizer: EventTensorizer | None = None
        self.net: RecurrentNet | None = None
        self.device_: torch.device = torch.device("cpu")
        # 0-based best epoch on the eval set (last epoch without one); the
        # refit trains best_iteration_ + 1 epochs.
        self.best_iteration_: int | None = None
        self.history_: list[dict] = []

    @property
    def task_type_resolved_(self) -> str:
        return self.device_.type.upper()

    @staticmethod
    def refit_params(params: dict, best_iteration: int) -> dict:
        return {**params, "n_epochs": int(best_iteration) + 1, "patience": None}

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _require_history(history: SequenceContext | None) -> SequenceContext:
        if history is None:
            raise ValueError("RecurrentNextEvent needs history=SequenceContext(...).")
        return history

    @staticmethod
    def _sequences_of(index: pd.Index, history: SequenceContext) -> list[str]:
        return list(pd.unique(history.events.loc[index, "sequence_id"]))

    def _targets(self, encoded: EncodedSequences, y: pd.Series) -> np.ndarray:
        targets = np.full(encoded.n_events + 1, IGNORE_TARGET, dtype=np.int64)
        col = {cls: i for i, cls in enumerate(self.classes_)}
        ids = y.map(col)
        keep = ids.notna().to_numpy()
        targets[encoded.flat_pos.loc[y.index[keep]].to_numpy()] = ids[keep].to_numpy(
            dtype=np.int64
        )
        return targets

    def _build_net(self) -> RecurrentNet:
        p = self.params
        return RecurrentNet(
            self.tensorizer.cardinalities,
            self.tensorizer.n_numeric,
            len(self.classes_),
            cell=p["cell"],
            emb_dim=p["emb_dim"],
            hidden_size=p["hidden_size"],
            num_layers=p["num_layers"],
            dropout=p["dropout"],
        )

    def _batches(self, n_sequences: int, rng: np.random.Generator | None):
        order = np.arange(n_sequences) if rng is None else rng.permutation(n_sequences)
        size = self.params["batch_size"]
        for start in range(0, n_sequences, size):
            yield order[start : start + size]

    @torch.no_grad()
    def _mean_loss(self, data: _DeviceData) -> float:
        self.net.eval()
        total, count = 0.0, 0
        for seq in self._batches(len(data.encoded.sequence_ids), None):
            cats, nums, lengths, _, targets = data.batch(seq)
            logits = self.net(cats, nums, lengths)
            total += nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                ignore_index=IGNORE_TARGET,
                reduction="sum",
            ).item()
            count += int((targets != IGNORE_TARGET).sum())
        return total / max(count, 1)

    # -- fit / predict -----------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_eval: pd.DataFrame | None = None,
        y_eval: pd.Series | None = None,
        *,
        history: SequenceContext | None = None,
    ) -> "RecurrentNextEvent":
        history = self._require_history(history)
        p = self.params
        seed = int(p["random_seed"])
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device_ = resolve_device(p["device"])
        if self.device_.type == "cpu":
            threads = resolve_thread_count(p["thread_count"])
            if threads > 0:
                torch.set_num_threads(threads)

        self.classes_ = sorted(pd.unique(y.dropna()).tolist())
        fit_ids = self._sequences_of(X.index, history)
        self.tensorizer = EventTensorizer(p["use_features"]).fit(history, fit_ids)
        encoded = self.tensorizer.transform(history, fit_ids)
        train = _DeviceData(encoded, self.device_, self._targets(encoded, y))
        evaluate = None
        if X_eval is not None and y_eval is not None and len(X_eval) > 0:
            eval_encoded = self.tensorizer.transform(
                history, self._sequences_of(X_eval.index, history)
            )
            evaluate = _DeviceData(
                eval_encoded, self.device_, self._targets(eval_encoded, y_eval)
            )

        self.net = self._build_net().to(self.device_)
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"]
        )
        steps_per_epoch = math.ceil(len(fit_ids) / p["batch_size"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            _cosine_with_warmup(p["max_epochs"] * steps_per_epoch, steps_per_epoch),
        )

        n_epochs = p["n_epochs"] or p["max_epochs"]
        early_stop = evaluate is not None and p["n_epochs"] is None
        best_loss, best_state, best_epoch, stale = math.inf, None, 0, 0
        self.history_ = []
        for epoch in range(n_epochs):
            started = time.perf_counter()
            self.net.train()
            total, count = 0.0, 0
            for seq in self._batches(len(fit_ids), rng):
                cats, nums, lengths, _, targets = train.batch(seq)
                logits = self.net(cats, nums, lengths)
                loss = nn.functional.cross_entropy(
                    logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_TARGET
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if p["grad_clip"]:
                    nn.utils.clip_grad_norm_(self.net.parameters(), p["grad_clip"])
                optimizer.step()
                scheduler.step()
                n_targets = int((targets != IGNORE_TARGET).sum())
                total += loss.item() * n_targets
                count += n_targets

            record = {
                "epoch": epoch,
                "train_loss": total / max(count, 1),
                "lr": optimizer.param_groups[0]["lr"],
            }
            if evaluate is not None:
                record["eval_log_loss"] = self._mean_loss(evaluate)
            record["seconds"] = time.perf_counter() - started
            self.history_.append(record)
            logger.info(
                "epoch %d train %.4f eval %s lr %.2e (%.1fs)",
                epoch,
                record["train_loss"],
                f"{record['eval_log_loss']:.4f}" if "eval_log_loss" in record else "-",
                record["lr"],
                record["seconds"],
            )

            if not early_stop:
                best_epoch = epoch
                continue
            if record["eval_log_loss"] < best_loss - 1e-5:
                best_loss, best_epoch, stale = record["eval_log_loss"], epoch, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                stale += 1
                if p["patience"] is not None and stale >= p["patience"]:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_iteration_ = best_epoch
        return self

    @torch.no_grad()
    def predict_proba(
        self, X: pd.DataFrame, *, history: SequenceContext | None = None
    ) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("Model is not fitted.")
        history = self._require_history(history)
        if len(X) == 0:
            return pd.DataFrame(columns=self.classes_, index=X.index, dtype=float)
        encoded = self.tensorizer.transform(history, self._sequences_of(X.index, history))
        data = _DeviceData(encoded, self.device_)
        out = torch.zeros(encoded.n_events + 1, len(self.classes_), device=self.device_)
        self.net.eval()
        for seq in self._batches(len(encoded.sequence_ids), None):
            cats, nums, lengths, index, _ = data.batch(seq)
            proba = torch.softmax(self.net(cats, nums, lengths), dim=-1)
            out[index.flatten()] = proba.flatten(0, 1)
        # The padding row was overwritten by padded steps; it is never read.
        rows = encoded.flat_pos.loc[X.index].to_numpy()
        values = out[torch.tensor(rows, device=self.device_)].double().cpu().numpy()
        values = np.clip(values, 1e-9, None)
        values /= values.sum(axis=1, keepdims=True)
        return pd.DataFrame(values, columns=self.classes_, index=X.index)

    # -- persistence -------------------------------------------------------

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        """Save weights (``.pt``) plus a JSON sidecar (classes, params, inputs)."""
        if self.net is None:
            raise RuntimeError("Model is not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)
        meta = {
            "classes": self.classes_,
            "params": self.params,
            "tensorizer": self.tensorizer.state(),
            "best_iteration": self.best_iteration_,
            "history": self.history_,
            "extra": extra or {},
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "RecurrentNextEvent":
        """Load a model written by :meth:`save`."""
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        model = cls(**(meta["params"] | {"device": device}))
        model.classes_ = list(meta["classes"])
        model.tensorizer = EventTensorizer.from_state(meta["tensorizer"])
        model.best_iteration_ = meta.get("best_iteration")
        model.history_ = meta.get("history", [])
        model.device_ = resolve_device(device)
        model.net = model._build_net().to(model.device_)
        model.net.load_state_dict(
            torch.load(path, map_location=model.device_, weights_only=True)
        )
        model.net.eval()
        return model
