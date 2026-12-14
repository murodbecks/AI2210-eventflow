"""Next-event models: one shared target, one interface, every architecture here.

Each model consumes the **raw event histories** (the CSV-shaped DataFrame with
``sequence_id``, ``event_index``, ``timestamp``, ``event_type``, ...) and
implements::

    model.fit(histories, eval_histories=None)
    proba = model.predict_proba(histories)   # one probability row per event row

``predict_proba`` row ``t`` returns ``P(event_type[t+1] | events 0..t)`` of the
same sequence, including each sequence's last row — exactly the test-time
prediction. Every model is built on the same per-event input frame
(:func:`eventflow.processing.build_inputs`), selected by its ``inputs``: the
CatBoost and MLP models read it one row at a time, the GRU and transformer
read it as a sequence. ``config`` holds every constructor argument of a model
(the experiment record). Validation and training never care.

Training/evaluation orchestration lives in :mod:`eventflow.main`.

Causality is each model's responsibility: row ``t`` may depend on events
``0..t`` of its own sequence only, never on the future or on other sequences.
``tests/test_modeling.py`` guards this by mutation.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, Pool
from torch import nn

from eventflow.processing import (
    LAYOUT_COLUMNS,
    DataProcessor,
    SensorCleaner,
    build_inputs,
    embedding_processor,
    get_categorical_column_names,
    sorted_events,
)
from eventflow.utils import IS_GPU_AVAILABLE, SEED


# --- target helpers ---
def next_event_type(df: pd.DataFrame) -> pd.Series:
    """``event_type[t+1]`` within each sequence, aligned to ``df``'s rows.

    This is every model's prediction target. The last row of every sequence
    gets NaN (there is no next event — that row is the one the test set asks
    about). Works on any row order.
    """
    sdf, order = sorted_events(df)
    nxt = sdf["event_type"].groupby(sdf["sequence_id"], sort=False).shift(-1).to_numpy()
    result = pd.Series(np.nan, index=df.index, dtype=object, name="next_event_type")
    result.iloc[order] = nxt
    return result


# --- interface ---
class NextEventModel(ABC):
    """A model mapping an event history to a next-event distribution.

    Optional attributes honored by the training entry point:
    - ``history_`` (after fit): per-step losses, ``{"train": [...],
      "holdout": [...], "holdout_steps": [...]}`` for neural models,
      per-iteration ``{"train": [...], "holdout": [...]}`` for boosted trees.
    - ``logger(payload, step)`` (before fit, optional): live metric sink set
      by :mod:`eventflow.main` — models never import wandb themselves.
    - ``history_live_`` (after fit): True when the model already streamed
      its curves through ``logger`` (the entry point then skips replay).
    - ``config``: every constructor argument of the model, logged as the
      run's configuration by :mod:`eventflow.main`.
    """

    classes_: list[str]
    logger = None

    def __init__(self):
        self.config: dict = {}  # every constructor argument; the run's record
        super().__init__()  # keeps nn.Module cooperating in the neural models

    @abstractmethod
    def fit(
        self, histories: pd.DataFrame, eval_histories: pd.DataFrame | None = None
    ) -> "NextEventModel":
        """Learn from raw histories; ``eval_histories`` may drive early stopping."""

    @abstractmethod
    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        """Per-row next-event probabilities: columns = classes, index = input's."""


# --- baselines ---
class MarginalModel(NextEventModel):
    """Predict the training event-frequency distribution for every row.

    About 2.2 validation Log Loss on this data. The spec's uniform 1/14
    baseline (~2.64) is weaker: it is ln(14).
    """

    def fit(self, histories, eval_histories=None):
        y = next_event_type(histories).dropna()
        self.classes_ = sorted(y.unique().tolist())
        self.marginal_ = (
            y.value_counts(normalize=True).reindex(self.classes_).to_numpy()
        )
        return self

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        proba = pd.DataFrame(
            np.tile(self.marginal_, (len(histories), 1)),
            index=histories.index,
            columns=self.classes_,
        )
        return proba


class PreviousEventModel(NextEventModel):
    """Smoothed transition table ``P(next | current event)`` (~1.81 on test).

    Laplace smoothing keeps rare transitions from producing zero
    probabilities; unseen current events fall back to the marginal.
    """

    def fit(self, histories, eval_histories=None):
        y = next_event_type(histories)
        pairs = pd.DataFrame(
            {"previous": histories["event_type"].to_numpy(), "next": y.to_numpy()}
        ).dropna()
        self.classes_ = sorted(pairs["next"].unique().tolist())
        counts = pd.crosstab(pairs["previous"], pairs["next"]).reindex(
            columns=self.classes_, fill_value=0.0
        )
        smoothed = counts + 1.0  # Laplace smoothing
        self.table_ = smoothed.div(smoothed.sum(axis=1), axis=0)
        self.marginal_ = smoothed.sum() / smoothed.sum().sum()
        return self

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        rows = self.table_.reindex(histories["event_type"].to_numpy())
        proba = rows.fillna(self.marginal_)
        proba.index = histories.index
        return proba.div(proba.sum(axis=1), axis=0)


# --- boosted-tree model ---
class CatBoostNextEvent(NextEventModel):
    """Gradient-boosted trees (CatBoost) over the per-event input frame.

    ``inputs`` selects the frame (default: the event's own columns, the
    identities of the last ``n_lags`` events and every history feature group;
    see :func:`eventflow.processing.build_inputs`). ``MultiClass`` loss *is*
    multiclass Log Loss, the project metric, and CatBoost handles NaN and
    categorical splits natively, so the frame goes in as built — except that
    a missing category has to be a string (CatBoost rejects pandas' ``NA``).
    The first ``skip_first`` events of a sequence are context only. Extra
    keyword arguments go to :class:`CatBoostClassifier` (e.g. ``task_type="GPU"``).
    """

    def __init__(
        self,
        inputs: tuple[str, ...] = ("raw", "lags", "history"),
        n_lags: int = 5,
        window_sizes: tuple[int, ...] = (10, 20, 50),
        skip_first: int = 50,
        **catboost_params,
    ):
        self.inputs, self.n_lags, self.window_sizes = (
            tuple(inputs),
            n_lags,
            tuple(window_sizes),
        )
        self.skip_first = skip_first
        self.catboost_params: dict = {
            "loss_function": "MultiClass",
            "eval_metric": "MultiClass",
            # MultiClass grows iterations x n_classes trees; 800 @ lr 0.1 is a
            # sensible full-data budget, with early stopping usually cutting it.
            "iterations": 800,
            "learning_rate": 0.1,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "early_stopping_rounds": 100,
            "thread_count": 8,
            "random_seed": SEED,
            "verbose": False,
        } | catboost_params
        self.config = {
            "inputs": list(self.inputs),
            "n_lags": n_lags,
            "window_sizes": list(self.window_sizes),
            "skip_first": skip_first,
            "catboost": self.catboost_params,
        }
        self.model: CatBoostClassifier | None = None

    def _frame(self, histories: pd.DataFrame) -> pd.DataFrame:
        frame = build_inputs(
            histories,
            self.inputs,
            n_lags=self.n_lags,
            window_sizes=self.window_sizes,
            classes=getattr(
                self, "classes_", None
            ),  # pin per-class columns once fitted
        )
        for column in get_categorical_column_names(frame):
            frame[column] = frame[column].fillna("")
        return frame.drop(columns=LAYOUT_COLUMNS)

    def _labeled_transitions(
        self, histories: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """Feature frame, next-event targets, and the trainable-row mask."""
        y = next_event_type(histories)
        keep = (
            y.notna() & (histories["event_index"].to_numpy() >= self.skip_first)
        ).to_numpy()
        return self._frame(histories), y, keep

    def fit(self, histories, eval_histories=None):
        # Pinned first: per-class history features are built for these classes.
        self.classes_ = sorted(next_event_type(histories).dropna().unique().tolist())
        features, y, keep = self._labeled_transitions(histories)
        pool = Pool(
            features[keep],
            label=y[keep].astype(str).to_numpy(),
            cat_features=get_categorical_column_names(features),
        )

        params = dict(self.catboost_params)
        eval_set = None
        if eval_histories is not None:
            eval_features, y_eval, eval_keep = self._labeled_transitions(eval_histories)
            eval_set = Pool(
                eval_features[eval_keep],
                label=y_eval[eval_keep].astype(str).to_numpy(),
                cat_features=get_categorical_column_names(eval_features),
            )
        else:
            params.pop("early_stopping_rounds", None)

        self.model = CatBoostClassifier(**params)
        self.model.fit(pool, eval_set=eval_set, verbose=False)
        self._record_history()
        return self

    def _record_history(self) -> None:
        """Per-iteration losses as ``{"train": [...], "holdout": [...]}``.

        ``holdout`` is the early-stopping eval subset and is present only when
        one drove fitting. Deep models later expose the same attribute with
        per-epoch values.
        """
        metric = self.catboost_params["eval_metric"]
        evals = self.model.get_evals_result()
        history = {"train": list(evals["learn"][metric])}
        for key, values in evals.items():
            if key != "learn":
                history["holdout"] = list(values[metric])
        self.history_ = history

    def feature_importance(self) -> pd.Series:
        """Prediction-values importance per feature, sorted descending."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        return (
            pd.Series(
                self.model.get_feature_importance(),
                index=self.model.feature_names_,
            )
            .sort_values(ascending=False)
            .rename("importance")
        )

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        raw = self.model.predict_proba(self._frame(histories))
        proba = pd.DataFrame(
            raw,
            columns=[str(c) for c in self.model.classes_],
            index=histories.index,
        )
        # Keep the full class list even if a class was rare in training.
        proba = proba.reindex(columns=self.classes_, fill_value=1e-9)
        return proba.div(proba.sum(axis=1), axis=0)


# --- neural training ---


def _encode(processor: DataProcessor, frame: pd.DataFrame) -> tuple:
    """Frame -> (embedding codes, numeric matrix) via a fitted processor.

    Ordinal codes shift by +1 and clip at 0, so 0 means unseen/missing and
    1..k are known categories — the ``nn.Embedding`` convention. The numeric
    matrix holds the scaled columns followed by the missing indicators.
    """
    encoded = processor.transform(frame)
    codes = np.clip(
        encoded[processor.categorical_columns_].to_numpy(dtype=np.float64) + 1.0,
        0.0,
        None,
    ).astype(np.int64)
    indicators = [f"is_{column}_missing" for column in processor.missing_columns_]
    numeric = encoded[processor.numeric_columns_ + indicators].to_numpy(
        dtype=np.float32
    )
    return torch.from_numpy(codes), torch.from_numpy(numeric)


def _lr_schedule(optimizer, schedule: str, total_steps: int):
    """``None`` for a constant learning rate; ``"warmup_cosine"`` is a per-step
    schedule with a linear warmup over the first 5% of the steps and a cosine
    decay to zero afterwards."""
    if schedule == "constant":
        return None
    if schedule != "warmup_cosine":
        raise ValueError(
            f"schedule must be 'constant' or 'warmup_cosine', got {schedule!r}"
        )
    warmup = max(1, total_steps // 20)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _fit_torch(
    network: nn.Module,
    train_batches: list,
    holdout_batches: list,
    *,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    logger=None,
    schedule: str = "constant",
    grad_clip: float = 0.0,
) -> dict:
    """Train ``network`` on the best available device; return per-step history.

    ``history_`` records one train loss per batch (step = batch index) and
    the holdout cross-entropy per epoch (``holdout_steps`` marks the batch
    step of each epoch end). Holdout loss drives early stopping and
    best-weight restore. ``logger(payload, step)``, when given, receives the
    same values live. ``schedule`` picks the learning-rate schedule
    (:func:`_lr_schedule`); ``grad_clip`` > 0 clips the gradient norm.
    """
    device = torch.device("cuda" if IS_GPU_AVAILABLE else "cpu")
    network.to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = _lr_schedule(optimizer, schedule, epochs * len(train_batches))
    history = {"train": [], "holdout": [], "holdout_steps": []}
    best_loss, best_state, stale, step = float("inf"), None, 0, 0
    for _ in range(epochs):
        network.train()
        for inputs, target in train_batches:
            inputs = tuple(t.to(device) for t in inputs)
            target = target.to(device)
            optimizer.zero_grad()
            loss = network.loss(inputs, target)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
            optimizer.step()
            if scheduler:
                scheduler.step()
            loss_value = loss.item()
            history["train"].append(loss_value)
            if logger:
                logger({"train/loss": loss_value}, step)
            step += 1
        network.eval()
        with torch.no_grad():
            holdout = float(
                np.mean(
                    [
                        network.loss(
                            tuple(t.to(device) for t in inputs), target.to(device)
                        ).item()
                        for inputs, target in holdout_batches
                    ]
                )
            )
        history["holdout"].append(holdout)
        history["holdout_steps"].append(step)
        if logger:
            logger({"train/holdout_loss": holdout}, step)
        if holdout < best_loss - 1e-4:
            best_loss, stale = holdout, 0
            best_state = {
                k: v.detach().clone() for k, v in network.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    network.to("cpu")
    return history


# --- snapshot models ---
class MLPNextEvent(NextEventModel, nn.Module):
    """Embeddings + MLP over the same input frame as CatBoostNextEvent, one row
    at a time — the "trees vs neural net on identical inputs" comparison.
    Each categorical column gets an embedding (32-dim, 8 for small
    vocabularies); the numerics are the standardized columns.
    """

    def __init__(
        self,
        inputs: tuple[str, ...] = ("raw", "lags", "history"),
        n_lags: int = 5,
        window_sizes: tuple[int, ...] = (10, 20, 50),
        skip_first: int = 50,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        epochs: int = 30,
        patience: int = 3,
        batch_size: int = 4096,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.inputs, self.n_lags, self.window_sizes = (
            tuple(inputs),
            n_lags,
            tuple(window_sizes),
        )
        self.skip_first = skip_first
        self.hidden, self.dropout = hidden, dropout
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.config = {
            "inputs": list(self.inputs),
            "n_lags": n_lags,
            "window_sizes": list(self.window_sizes),
            "skip_first": skip_first,
            "hidden": list(hidden),
            "dropout": dropout,
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
        }
        self.processor_: DataProcessor | None = None

    def _frame(self, histories: pd.DataFrame) -> pd.DataFrame:
        frame = build_inputs(
            histories,
            self.inputs,
            n_lags=self.n_lags,
            window_sizes=self.window_sizes,
            classes=getattr(
                self, "classes_", None
            ),  # pin per-class columns once fitted
        )
        return frame.drop(columns=LAYOUT_COLUMNS)

    def fit(self, histories, eval_histories=None):
        y = next_event_type(histories)
        self.classes_ = sorted(y.dropna().unique().tolist())
        class_to_index = {cls: i for i, cls in enumerate(self.classes_)}
        keep = (
            y.notna() & (histories["event_index"].to_numpy() >= self.skip_first)
        ).to_numpy()

        self.processor_ = embedding_processor().fit(self._frame(histories)[keep])
        x_cat, x_num = _encode(self.processor_, self._frame(histories)[keep])
        target = torch.from_numpy(y[keep].map(class_to_index).to_numpy(dtype=np.int64))
        holdout_batches = []
        if eval_histories is not None:
            y_eval = next_event_type(eval_histories)
            keep_eval = (
                y_eval.notna()
                & (eval_histories["event_index"].to_numpy() >= self.skip_first)
            ).to_numpy()
            eval_cat, eval_num = _encode(
                self.processor_, self._frame(eval_histories)[keep_eval]
            )
            eval_target = torch.from_numpy(
                y_eval[keep_eval].map(class_to_index).to_numpy(dtype=np.int64)
            )
            holdout_batches = [
                (
                    (
                        eval_cat[i : i + self.batch_size],
                        eval_num[i : i + self.batch_size],
                    ),
                    eval_target[i : i + self.batch_size],
                )
                for i in range(0, len(eval_target), self.batch_size)
            ]
        if not holdout_batches:  # keep early stopping functional without eval data
            holdout_batches = [((x_cat[:1024], x_num[:1024]), target[:1024])]

        # The network, once the input sizes are known (no embeddings when the
        # inputs hold no categorical column).
        categories = getattr(self.processor_.categorical_encoder_, "categories_", [])
        sizes = [len(values) for values in categories]
        dims = [32 if size > 10 else 8 for size in sizes]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size + 1, dim) for size, dim in zip(sizes, dims)]
        )
        layers, in_dim = [], sum(dims) + x_num.shape[1]
        for width in self.hidden:
            layers += [nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(self.dropout)]
            in_dim = width
        layers.append(nn.Linear(in_dim, len(self.classes_)))
        self.mlp = nn.Sequential(*layers)

        generator = torch.Generator().manual_seed(SEED)
        rows = torch.randperm(len(target), generator=generator)
        train_batches = []
        for i in range(0, len(target), self.batch_size):
            idx = rows[i : i + self.batch_size]
            train_batches.append(((x_cat[idx], x_num[idx]), target[idx]))

        logger = getattr(self, "logger", None)
        self.history_ = _fit_torch(
            self,
            train_batches,
            holdout_batches,
            epochs=self.epochs,
            patience=self.patience,
            lr=self.lr,
            weight_decay=self.weight_decay,
            logger=logger,
        )
        self.history_live_ = logger is not None
        return self

    def forward(self, x_cat, x_num):
        embedded = [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
        return self.mlp(torch.cat(embedded + [x_num], dim=1))

    def loss(self, inputs, target):
        return nn.functional.cross_entropy(self.forward(*inputs), target)

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.processor_ is None:
            raise RuntimeError("Model is not fitted.")
        x_cat, x_num = _encode(self.processor_, self._frame(histories))
        self.eval()
        with torch.no_grad():
            logits = self(x_cat, x_num)
        proba = torch.softmax(logits, dim=1).numpy()
        return pd.DataFrame(proba, columns=self.classes_, index=histories.index)


# --- sequence models ---
# Deep models that read the history one event at a time: the per-event rows
# of the input frame, sorted by (sequence, event), are the input sequence; the
# loss is taken at every transition; ``predict_proba`` returns one probability
# row per event row.

IGNORE_INDEX = -100  # target code at steps that carry no loss
MAX_STEPS = 512  # learned position table (histories are at most 250 events)
BIN_LIMIT = 5.0  # value tokens span z-scores in [-BIN_LIMIT, BIN_LIMIT]


def _sequence_batches(codes, nums, lengths, target, batch_size):
    """Padded batches over sequences stored row after row in ``codes`` / ``nums``
    (an all-zero padding row appended). Yields ``(index, inputs, target)``:
    ``index[b, t]`` is the flat row of step ``t`` of sequence ``b`` — the
    padding row past its end — and ``inputs`` is the gathered
    ``(codes, nums, lengths)`` of the batch.
    """
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    for start in range(0, len(lengths), batch_size):
        seqs = slice(start, start + batch_size)
        steps = np.arange(int(lengths[seqs].max()))
        index = torch.from_numpy(offsets[seqs][:, None] + steps[None, :])
        index[steps[None, :] >= lengths[seqs][:, None]] = len(codes) - 1
        inputs = (codes[index], nums[index], torch.from_numpy(lengths[seqs]))
        yield index, inputs, None if target is None else target[index]


class _SequenceModel(NextEventModel, nn.Module):
    """Reads histories one event at a time.

    The input frame (:func:`eventflow.processing.build_inputs`) sorted by
    (sequence, event) is the input sequence, sequences back to back; the loss
    is taken at every transition from ``skip_first`` on; ``predict_proba``
    returns one probability row per event row, in the input's order.
    Subclasses build their layers in ``_build`` and define ``forward`` over
    padded ``(codes, nums, lengths)`` batches.
    """

    def __init__(
        self,
        inputs,
        n_lags,
        window_sizes,
        skip_first,
        epochs,
        patience,
        batch_size,
        lr,
        weight_decay,
        schedule,
        grad_clip,
        fill="median",
        spike_k=0.0,
        spike_fill="median",
        clip=0.0,
    ):
        super().__init__()
        self.cleaner = SensorCleaner(spike_k, spike_fill, clip, fill)
        self.inputs, self.n_lags, self.window_sizes = (
            tuple(inputs),
            n_lags,
            tuple(window_sizes),
        )
        self.skip_first = skip_first
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.schedule, self.grad_clip = schedule, grad_clip
        self.config = {
            "inputs": list(self.inputs),
            "n_lags": n_lags,
            "window_sizes": list(self.window_sizes),
            "skip_first": skip_first,
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "schedule": schedule,
            "grad_clip": grad_clip,
            "fill": fill,
            "spike_k": spike_k,
            "spike_fill": spike_fill,
            "clip": clip,
        }
        self.processor_: DataProcessor | None = None

    def _frame(self, histories):
        """The input frame sorted by (sequence, event), plus the sort order."""
        cleaned = self.cleaner.transform(histories)
        frame, order = sorted_events(
            build_inputs(
                cleaned,
                self.inputs,
                n_lags=self.n_lags,
                window_sizes=self.window_sizes,
                classes=self.classes_,
            )
        )
        flags = self.cleaner.flag_columns if self.cleaner.active else []
        if flags:  # cleaning flags ride along (build_inputs drops them)
            frame = frame.copy()
            frame[flags] = cleaned[flags].to_numpy()[order]
        return frame, order

    def _build(self, cat_sizes, n_num, n_classes):
        raise NotImplementedError

    def _sequences(self, frame, targets=None):
        """``(codes, nums, lengths, target)``: one row per event, sequences back
        to back, plus an all-zero padding row. ``target`` is the next-event
        class code per step, ``IGNORE_INDEX`` where there is no loss."""
        codes, nums = _encode(self.processor_, frame.drop(columns=LAYOUT_COLUMNS))
        codes = torch.cat([codes, codes.new_zeros(1, codes.shape[1])])
        nums = torch.cat([nums, nums.new_zeros(1, nums.shape[1])])
        lengths = frame.groupby("sequence_id", sort=False).size().to_numpy()
        target = None
        if targets is not None:
            target = targets.map({cls: i for i, cls in enumerate(self.classes_)})
            target = target.fillna(IGNORE_INDEX).to_numpy(dtype=np.int64)
            target[frame["event_index"].to_numpy() < self.skip_first] = IGNORE_INDEX
            target = torch.from_numpy(np.r_[target, IGNORE_INDEX])
        return codes, nums, lengths, target

    def _training_batches(self, frame, histories) -> list:
        """Padded ``(inputs, target)`` batches over ``frame``, the sorted input
        frame of ``histories``. The targets come from the raw histories, so the
        input frame need not carry ``event_type`` itself."""
        codes, nums, lengths, target = self._sequences(
            frame, next_event_type(histories).reindex(frame.index)
        )
        return [
            (inputs, batch_target)
            for _, inputs, batch_target in _sequence_batches(
                codes, nums, lengths, target, self.batch_size
            )
        ]

    def fit(self, histories, eval_histories=None):
        self.classes_ = sorted(next_event_type(histories).dropna().unique().tolist())
        self.cleaner.fit(histories)
        frame, _ = self._frame(histories)
        # Standardization from the training rows only; missing numerics get a flag.
        self.processor_ = embedding_processor(add_missing_indicators=True).fit(
            frame.drop(columns=LAYOUT_COLUMNS)
        )
        train = self._training_batches(frame, histories)
        holdout = train[:1]  # keeps early stopping functional without eval data
        if eval_histories is not None:
            eval_frame = self._frame(eval_histories)[0]
            holdout = self._training_batches(eval_frame, eval_histories)

        categories = getattr(
            self.processor_.categorical_encoder_, "categories_", []
        )  # empty when the inputs hold no categorical column
        self._build(
            [len(values) + 1 for values in categories],
            len(self.processor_.numeric_columns_)
            + len(self.processor_.missing_columns_),
            len(self.classes_),
        )
        logger = getattr(self, "logger", None)
        self.history_ = _fit_torch(
            self,
            train,
            holdout,
            epochs=self.epochs,
            patience=self.patience,
            lr=self.lr,
            weight_decay=self.weight_decay,
            logger=logger,
            schedule=self.schedule,
            grad_clip=self.grad_clip,
        )
        self.history_live_ = logger is not None
        return self

    def loss(self, inputs, target):
        logits = self.forward(*inputs)
        return nn.functional.cross_entropy(
            logits.flatten(0, 1), target.flatten(), ignore_index=IGNORE_INDEX
        )

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.processor_ is None:
            raise RuntimeError("Model is not fitted.")
        frame, order = self._frame(histories)
        codes, nums, lengths, _ = self._sequences(frame)
        proba = torch.zeros(len(codes), len(self.classes_))
        self.eval()
        with torch.no_grad():
            for index, inputs, _ in _sequence_batches(
                codes, nums, lengths, None, self.batch_size
            ):
                # Padded steps land on the padding row, which is never read.
                proba[index] = torch.softmax(self(*inputs), dim=-1)
        rows = np.empty((len(histories), len(self.classes_)))
        rows[order] = proba[:-1].numpy()  # (sequence, event) order -> input rows
        return pd.DataFrame(rows, columns=self.classes_, index=histories.index)


class GRUNextEvent(_SequenceModel):
    """GRU over the event sequence: one causal pass per sequence.

    Step ``t`` reads the event's ``inputs`` row (default: its own columns plus
    every history feature group).
    The recurrent state carries the whole history, so ``"lags"`` do not apply.
    """

    def __init__(
        self,
        inputs: tuple[str, ...] = ("raw", "history"),
        window_sizes: tuple[int, ...] = (10, 20, 50),
        skip_first: int = 50,
        hidden: int = 128,
        layers: int = 2,
        emb_dim: int = 16,
        dropout: float = 0.2,
        epochs: int = 40,
        patience: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        schedule: str = "constant",
        grad_clip: float = 0.0,
        fill: str = "median",
        spike_k: float = 0.0,
        spike_fill: str = "median",
        clip: float = 0.0,
    ):
        if "lags" in inputs:
            raise ValueError(
                "the GRU reads the whole history itself: 'lags' do not apply"
            )
        self.hidden, self.layers, self.emb_dim, self.dropout = (
            hidden,
            layers,
            emb_dim,
            dropout,
        )
        super().__init__(
            inputs,
            0,
            window_sizes,
            skip_first,
            epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            schedule,
            grad_clip,
            fill,
            spike_k,
            spike_fill,
            clip,
        )
        self.config |= {
            "hidden": hidden,
            "layers": layers,
            "emb_dim": emb_dim,
            "dropout": dropout,
        }

    def _build(self, cat_sizes, n_num, n_classes):
        """Embeddings + numerics -> projection -> GRU -> class logits per step."""
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, self.emb_dim, padding_idx=0) for size in cat_sizes
        )
        self.project = nn.Sequential(
            nn.Linear(self.emb_dim * len(cat_sizes) + n_num, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.gru = nn.GRU(
            self.hidden,
            self.hidden,
            self.layers,
            batch_first=True,
            dropout=self.dropout if self.layers > 1 else 0.0,
        )
        self.head = nn.Linear(self.hidden, n_classes)

    def forward(self, codes, nums, lengths):
        embedded = torch.cat(
            [emb(codes[..., j]) for j, emb in enumerate(self.embeddings)] + [nums],
            dim=-1,
        )
        packed = nn.utils.rnn.pack_padded_sequence(
            self.project(embedded),
            lengths.cpu(),  # pack_padded_sequence insists on CPU lengths
            batch_first=True,
            enforce_sorted=False,
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=codes.shape[1]
        )
        return self.head(out)


class TransformerNextEvent(_SequenceModel):
    """Causal transformer over the input frame: one token per event, the sum of
    the row's categorical embeddings and its numerics.

    ``numeric_tokens`` picks how the numerics enter the token: ``"linear"``
    projects them; ``"bins"`` buckets each standardized value into ``n_bins``
    uniform tokens with one embedding table per column (Chronos-style value
    tokenization); ``"patch"`` projects the last ``patch_len`` events' values
    together through a 1-D convolution (TimesFM-style patching, stride 1).
    """

    def __init__(
        self,
        inputs: tuple[str, ...] = ("raw", "lags", "history"),
        n_lags: int = 5,
        window_sizes: tuple[int, ...] = (10, 20, 50),
        skip_first: int = 50,
        d_model: int = 128,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        numeric_tokens: str = "linear",
        n_bins: int = 64,
        patch_len: int = 8,
        epochs: int = 40,
        patience: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        schedule: str = "constant",
        grad_clip: float = 0.0,
        fill: str = "median",
        spike_k: float = 0.0,
        spike_fill: str = "median",
        clip: float = 0.0,
    ):
        if numeric_tokens not in ("linear", "bins", "patch"):
            raise ValueError(
                f"numeric_tokens must be 'linear', 'bins' or 'patch', got {numeric_tokens!r}"
            )
        self.d_model, self.layers, self.heads, self.dropout = (
            d_model,
            layers,
            heads,
            dropout,
        )
        self.numeric_tokens, self.n_bins, self.patch_len = (
            numeric_tokens,
            n_bins,
            patch_len,
        )
        super().__init__(
            inputs,
            n_lags,
            window_sizes,
            skip_first,
            epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            schedule,
            grad_clip,
            fill,
            spike_k,
            spike_fill,
            clip,
        )
        self.config |= {
            "d_model": d_model,
            "layers": layers,
            "heads": heads,
            "dropout": dropout,
            "numeric_tokens": numeric_tokens,
            "n_bins": n_bins,
            "patch_len": patch_len,
        }

    def _build(self, cat_sizes, n_num, n_classes):
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, self.d_model, padding_idx=0) for size in cat_sizes
        )
        if self.numeric_tokens == "linear":
            self.values = nn.Linear(n_num, self.d_model)
        elif self.numeric_tokens == "bins":
            self.values = nn.ModuleList(
                nn.Embedding(self.n_bins, self.d_model) for _ in range(n_num)
            )
        else:
            self.values = nn.Conv1d(n_num, self.d_model, kernel_size=self.patch_len)
        self.position = nn.Embedding(MAX_STEPS, self.d_model)
        # Small-std embeddings: a token sums many tables, so unit-variance
        # ones would swamp the residual stream.
        tables = [self.position, *self.embeddings]
        tables += list(self.values) if self.numeric_tokens == "bins" else []
        for table in tables:
            nn.init.normal_(table.weight, std=0.02)
        block = nn.TransformerEncoderLayer(
            self.d_model,
            self.heads,
            dim_feedforward=4 * self.d_model,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block,
            self.layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(self.d_model, n_classes)

    def _values(self, nums):
        """The numeric part of a token: ``[batch, steps, d_model]``."""
        if self.numeric_tokens == "linear":
            return self.values(nums)
        if self.numeric_tokens == "bins":
            ids = ((nums + BIN_LIMIT) / (2 * BIN_LIMIT) * self.n_bins).long()
            ids.clamp_(0, self.n_bins - 1)  # edge bins are unbounded
            return sum(emb(ids[..., j]) for j, emb in enumerate(self.values))
        padded = nn.functional.pad(
            nums.transpose(1, 2), (self.patch_len - 1, 0)
        )  # past events only
        return self.values(padded).transpose(1, 2)

    def forward(self, codes, nums, lengths):
        tokens = self.position.weight[: codes.shape[1]] + self._values(nums)
        for j, emb in enumerate(self.embeddings):
            tokens = tokens + emb(codes[..., j])
        steps = torch.arange(codes.shape[1], device=codes.device)
        causal = torch.triu(
            torch.ones(len(steps), len(steps), dtype=torch.bool, device=codes.device), 1
        )
        padding = steps[None, :] >= lengths[:, None]
        return self.head(
            self.encoder(tokens, mask=causal, src_key_padding_mask=padding)
        )


MODEL_REGISTRY: dict[str, type[NextEventModel]] = {
    "marginal": MarginalModel,
    "previous_event": PreviousEventModel,
    "catboost": CatBoostNextEvent,
    "mlp": MLPNextEvent,
    "gru": GRUNextEvent,
    "transformer": TransformerNextEvent,
}


def make_model(name: str, **kwargs) -> NextEventModel:
    """Instantiate a registered model by name (used by the main CLI)."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
