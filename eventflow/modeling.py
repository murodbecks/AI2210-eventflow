"""Next-event models: one shared target, one interface, every architecture here.

Each model consumes the **raw event histories** (the CSV-shaped DataFrame with
``sequence_id``, ``event_index``, ``timestamp``, ``event_type``, ...) and
implements::

    model.fit(histories, eval_histories=None)
    proba = model.predict_proba(histories)   # one probability row per event row

``predict_proba`` row ``t`` returns ``P(event_type[t+1] | events 0..t)`` of the
same sequence, including each sequence's last row — exactly the test-time
prediction. Because the interface speaks in raw histories, tabular models do
their own framing internally while sequence models (GRU, transformer) can
skip it entirely; validation and training never care.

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
from pandas.api.types import is_string_dtype
from torch import nn

from eventflow.processing import (
    DataProcessor,
    add_history_features,
    get_categorical_column_names,
)
from eventflow.utils import IS_GPU_AVAILABLE, SEED

# Categorical per-event context fields (always present, never missing). The
# reduced-column mode for tabular models: event identity lags + these fields.
EVENT_CONTEXT_COLUMNS: tuple[str, ...] = (
    "subsystem",
    "severity",
    "shift_code",
    "operator_group",
    "device_family",
    "firmware_channel",
)

# Token used when a lag has no history yet (sequence start): the lag feature
# is defined as "START" until k events exist.
START_TOKEN = "START"


# --- target helpers ---
def _sorted_copy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a (sequence_id, event_index)-sorted copy plus the sort order."""
    codes = pd.factorize(df["sequence_id"], sort=False)[0]
    order = np.lexsort((df["event_index"].to_numpy(), codes))
    return df.iloc[order], order


def next_event_type(df: pd.DataFrame) -> pd.Series:
    """``event_type[t+1]`` within each sequence, aligned to ``df``'s rows.

    This is every model's prediction target. The last row of every sequence
    gets NaN (there is no next event — that row is the one the test set asks
    about). Works on any row order.
    """
    sdf, order = _sorted_copy(df)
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
    """

    classes_: list[str]
    logger = None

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
    """Predict the training event-frequency distribution for every row (~2.64)."""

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
    """Gradient-boosted trees (CatBoost) over a per-row lag snapshot.

    Representation: the raw context fields plus the last ``n_lags`` event and
    subsystem identities (``*_lag_0`` is the current event; a lag with no
    history yet is ``START``) — a learned, feature-rich version of the
    previous-event baseline, and the first rung of the feature ladder: every
    added feature group becomes an ablation.

    ``MultiClass`` loss *is* multiclass Log Loss, matching the project metric,
    and CatBoost handles NaN and native categorical splits, so the snapshot
    goes in as built. Pass ``task_type="GPU"`` to use the cluster GPUs
    (verified working there); the default CPU mode is slower but portable.

    Parameters
    ----------
    n_lags:
        How many past events (and subsystems) to expose. ``n_lags=5`` gives
        the model a 5th-order Markov view of event identity.
    min_position:
        Drop training transitions before this ``event_index`` — the first
        ~50 positions have a different event mix (EDA) and test prefixes are
        all >= 90 events long.
    context_only:
        Restrict the snapshot to event identity lags plus
        ``EVENT_CONTEXT_COLUMNS``. The default (False) uses every column
        except ``sequence_id`` — sensors, timestamp, event_index — whose
        missing values CatBoost handles natively.
    feature_groups:
        History feature groups from
        :func:`eventflow.processing.add_history_features` to add to the
        snapshot (``HISTORY_FEATURE_GROUPS`` = all of them; default none).
    window_sizes:
        Window lengths (in events) for the windowed groups.
    lag_columns:
        Per-event columns that are lagged ``n_lags`` times (``*_lag_0`` is the
        current event, ``START`` where the history is shorter; columns absent
        from the data are skipped). The default lags the event and subsystem
        identity; any raw per-event column works, e.g.
        ``("event_type", "severity", "operator_group", "load_reading")``.
    """

    def __init__(
        self,
        n_lags: int = 5,
        min_position: int = 50,
        context_only: bool = False,
        feature_groups: tuple[str, ...] = (),
        window_sizes: tuple[int, ...] = (10, 20, 50),
        lag_columns: tuple[str, ...] = ("event_type", "subsystem"),
        **params,
    ):
        self.n_lags = n_lags
        self.min_position = min_position
        self.context_only = context_only
        self.feature_groups = tuple(feature_groups)
        self.window_sizes = tuple(window_sizes)
        self.lag_columns = tuple(lag_columns)
        self.params: dict = {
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
        } | params
        self.model: CatBoostClassifier | None = None

    def _build_features(self, histories: pd.DataFrame) -> pd.DataFrame:
        # History summaries first (causal, so order-independent); the class
        # vocabulary stays pinned to the fitted classes at predict time.
        if self.feature_groups:
            histories = add_history_features(
                histories,
                groups=self.feature_groups,
                window_sizes=self.window_sizes,
                classes=getattr(self, "classes_", None),
            )
        sdf, order = _sorted_copy(histories)
        grouped = sdf.groupby("sequence_id", sort=False)
        if self.context_only:
            out = {
                column: sdf[column] for column in EVENT_CONTEXT_COLUMNS if column in sdf
            }
        else:
            out = {
                column: sdf[column] for column in sdf.columns if column != "sequence_id"
            }
        for column in self.lag_columns:
            if column not in sdf:  # e.g. no subsystem column in the data
                continue
            name = "event" if column == "event_type" else column  # event_lag_k
            for k in range(self.n_lags):
                lag = grouped[column].shift(k)
                if is_string_dtype(lag):
                    lag = lag.fillna(START_TOKEN)
                out[f"{name}_lag_{k}"] = lag
        features = pd.DataFrame(out, index=sdf.index)
        return features.iloc[np.argsort(order)]

    def _labeled_transitions(
        self, histories: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """Feature frame, next-event targets, and the trainable-row mask."""
        y = next_event_type(histories)
        keep = (
            y.notna() & (histories["event_index"].to_numpy() >= self.min_position)
        ).to_numpy()
        return self._build_features(histories), y, keep

    def fit(self, histories, eval_histories=None):
        # Pinned first: per-class history features are built for these classes.
        self.classes_ = sorted(next_event_type(histories).dropna().unique().tolist())
        features, y, keep = self._labeled_transitions(histories)
        pool = Pool(
            features[keep],
            label=y[keep].astype(str).to_numpy(),
            cat_features=get_categorical_column_names(features),
        )

        params = dict(self.params)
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
        metric = self.params["eval_metric"]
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
        raw = self.model.predict_proba(self._build_features(histories))
        proba = pd.DataFrame(
            raw,
            columns=[str(c) for c in self.model.classes_],
            index=histories.index,
        )
        # Keep the full class list even if a class was rare in training.
        proba = proba.reindex(columns=self.classes_, fill_value=1e-9)
        return proba.div(proba.sum(axis=1), axis=0)


# --- deep models ---


def _embedding_processor(**overrides) -> DataProcessor:
    """Preprocessing that feeds ``nn.Embedding`` + standardized numerics: ordinal
    category codes, median-imputed and z-scored numerics (fitted on train only)."""
    return DataProcessor(
        numerical_imputer="simple",
        scaler="standard",
        categorical_imputer="constant",
        categorical_encoder="ordinal",
        **overrides,
    )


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


class _MLPNet(nn.Module):
    def __init__(self, cat_sizes, n_num, hidden, dropout, n_classes):
        super().__init__()
        dims = [32 if size > 10 else 8 for size in cat_sizes]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size + 1, dim) for size, dim in zip(cat_sizes, dims)]
        )
        layers, in_dim = [], sum(dims) + n_num
        for width in hidden:
            layers += [nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(dropout)]
            in_dim = width
        layers.append(nn.Linear(in_dim, n_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_num):
        embedded = [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
        return self.mlp(torch.cat(embedded + [x_num], dim=1))

    def loss(self, inputs, target):
        return nn.functional.cross_entropy(self.forward(*inputs), target)


class MLPNextEvent(NextEventModel):
    """Embeddings + MLP over the same lag snapshot as CatBoostNextEvent.

    The controlled "trees vs neural net on identical features" comparison:
    same columns, same lags — the difference is purely the learner. Expect
    parity at best (trees are strong on tabular snapshots); its value is the
    evidence, and the shared plumbing every later deep model reuses.
    """

    def __init__(
        self,
        n_lags: int = 5,
        min_position: int = 50,
        context_only: bool = False,
        feature_groups: tuple[str, ...] = (),
        window_sizes: tuple[int, ...] = (10, 20, 50),
        lag_columns: tuple[str, ...] = ("event_type", "subsystem"),
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        epochs: int = 30,
        patience: int = 3,
        batch_size: int = 4096,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        **params,
    ):
        self.n_lags = n_lags
        self.min_position = min_position
        self.context_only = context_only
        self.feature_groups = tuple(feature_groups)
        self.window_sizes = tuple(window_sizes)
        self.lag_columns = tuple(lag_columns)
        self.params: dict = {
            "n_lags": n_lags,
            "context_only": context_only,
            "feature_groups": list(self.feature_groups),
            "window_sizes": list(self.window_sizes),
            "lag_columns": list(self.lag_columns),
            "hidden": list(hidden),
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
        } | params
        self.hidden, self.dropout = hidden, dropout
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.network: _MLPNet | None = None

    def fit(self, histories, eval_histories=None):
        y = next_event_type(histories)
        self.classes_ = sorted(y.dropna().unique().tolist())
        class_to_index = {cls: i for i, cls in enumerate(self.classes_)}
        keep = (
            y.notna() & (histories["event_index"].to_numpy() >= self.min_position)
        ).to_numpy()

        snapshot = _snapshot(histories, self)[keep]
        self.processor_ = _embedding_processor().fit(snapshot)  # training rows only
        x_cat, x_num = _encode(self.processor_, snapshot)
        target = torch.from_numpy(y[keep].map(class_to_index).to_numpy(dtype=np.int64))
        holdout_batches = []
        if eval_histories is not None:
            y_eval = next_event_type(eval_histories)
            keep_eval = (
                y_eval.notna()
                & (eval_histories["event_index"].to_numpy() >= self.min_position)
            ).to_numpy()
            eval_cat, eval_num = _encode(
                self.processor_, _snapshot(eval_histories, self)[keep_eval]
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

        network = _MLPNet(
            [len(c) for c in self.processor_.categorical_encoder_.categories_],
            x_num.shape[1],
            self.hidden,
            self.dropout,
            len(self.classes_),
        )
        generator = torch.Generator().manual_seed(SEED)
        rows = torch.randperm(len(target), generator=generator)
        train_batches = []
        for i in range(0, len(target), self.batch_size):
            idx = rows[i : i + self.batch_size]
            train_batches.append(((x_cat[idx], x_num[idx]), target[idx]))

        logger = getattr(self, "logger", None)
        self.history_ = _fit_torch(
            network,
            train_batches,
            holdout_batches,
            epochs=self.epochs,
            patience=self.patience,
            lr=self.lr,
            weight_decay=self.weight_decay,
            logger=logger,
        )
        self.history_live_ = logger is not None
        self.network = network
        return self

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.network is None:
            raise RuntimeError("Model is not fitted.")
        x_cat, x_num = _encode(self.processor_, _snapshot(histories, self))
        self.network.eval()
        with torch.no_grad():
            logits = self.network(x_cat, x_num)
        proba = torch.softmax(logits, dim=1).numpy()
        return pd.DataFrame(proba, columns=self.classes_, index=histories.index)


# --- sequence models ---
# Deep models that read the history one event at a time: the per-event rows
# of a sorted history are the input sequence, the loss is taken at every
# transition, and ``predict_proba`` returns one probability row per event row.

IGNORE_INDEX = -100  # target code at steps that carry no loss
MAX_STEPS = 512  # learned position table (histories are at most 250 events)
BIN_LIMIT = 5.0  # value tokens span z-scores in [-BIN_LIMIT, BIN_LIMIT]


def _snapshot(histories, model) -> pd.DataFrame:
    """The CatBoost lag snapshot for ``model``'s framing (``n_lags``,
    ``lag_columns``, ``context_only``, ``feature_groups``, ``window_sizes``).
    Per-class feature columns are pinned to ``model``'s fitted classes once it
    has them."""
    builder = CatBoostNextEvent(
        n_lags=model.n_lags,
        min_position=model.min_position,
        context_only=model.context_only,
        feature_groups=model.feature_groups,
        window_sizes=model.window_sizes,
        lag_columns=model.lag_columns,
    )
    if hasattr(model, "classes_"):
        builder.classes_ = model.classes_
    return builder._build_features(histories)


class _StepNet(nn.Module):
    """A net with class logits at every step; the loss skips steps whose
    target is ``IGNORE_INDEX``."""

    def loss(self, inputs, target):
        logits = self.forward(*inputs)
        return nn.functional.cross_entropy(
            logits.flatten(0, 1), target.flatten(), ignore_index=IGNORE_INDEX
        )


class _GRUNet(_StepNet):
    """Embeddings + numerics -> projection -> GRU."""

    def __init__(self, cat_sizes, n_num, n_classes, emb_dim, hidden, layers, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, emb_dim, padding_idx=0) for size in cat_sizes
        )
        self.project = nn.Sequential(
            nn.Linear(emb_dim * len(cat_sizes) + n_num, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            hidden,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, n_classes)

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


class _TransformerNet(_StepNet):
    """Snapshot tokens -> causal transformer.

    ``numeric`` picks how the numeric columns enter a token: ``"linear"``
    projects them; ``"bins"`` buckets each standardized value into ``n_bins``
    uniform tokens with one embedding table per column (Chronos-style value
    tokenization); ``"patch"`` projects the last ``patch_len`` events' values
    together through a 1-D convolution (TimesFM-style patching, stride 1).
    """

    def __init__(
        self,
        cat_sizes,
        n_num,
        n_classes,
        d_model,
        layers,
        heads,
        dropout,
        numeric,
        n_bins,
        patch_len,
    ):
        super().__init__()
        if numeric not in ("linear", "bins", "patch"):
            raise ValueError(
                f"numeric must be 'linear', 'bins' or 'patch', got {numeric!r}"
            )
        self.numeric, self.n_bins, self.patch_len = numeric, n_bins, patch_len
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, d_model, padding_idx=0) for size in cat_sizes
        )
        if numeric == "linear":
            self.values = nn.Linear(n_num, d_model)
        elif numeric == "bins":
            self.values = nn.ModuleList(
                nn.Embedding(n_bins, d_model) for _ in range(n_num)
            )
        else:
            self.values = nn.Conv1d(n_num, d_model, kernel_size=patch_len)
        self.position = nn.Embedding(MAX_STEPS, d_model)
        # Small-std embeddings: a token sums many tables, so unit-variance
        # ones would swamp the residual stream.
        tables = [self.position, *self.embeddings]
        tables += list(self.values) if numeric == "bins" else []
        for embedding in tables:
            nn.init.normal_(embedding.weight, std=0.02)
        block = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, n_classes)

    def _values(self, nums):
        """The numeric part of a token: ``[batch, steps, d_model]``."""
        if self.numeric == "linear":
            return self.values(nums)
        if self.numeric == "bins":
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


class _SequenceModel(NextEventModel):
    """Reads histories one event at a time.

    ``_frame`` turns a history into its per-event input rows sorted by
    (sequence, event) — sequences back to back — keeping ``sequence_id`` and
    ``event_index`` for the layout and the loss mask; ``_network`` builds the
    net. The loss is taken at every transition with ``event_index >=
    min_position``; ``predict_proba`` returns one probability row per event
    row, in the input's order.
    """

    def __init__(
        self,
        min_position,
        feature_groups,
        window_sizes,
        epochs,
        patience,
        batch_size,
        lr,
        weight_decay,
        schedule="constant",
        grad_clip=0.0,
    ):
        self.min_position = min_position
        self.feature_groups, self.window_sizes = (
            tuple(feature_groups),
            tuple(window_sizes),
        )
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.schedule, self.grad_clip = schedule, grad_clip
        self.params: dict = {
            "min_position": min_position,
            "feature_groups": list(self.feature_groups),
            "window_sizes": list(self.window_sizes),
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "schedule": schedule,
            "grad_clip": grad_clip,
        }
        self.network = None

    def _frame(self, histories):
        raise NotImplementedError

    def _network(self, processor: DataProcessor, n_classes: int) -> _StepNet:
        raise NotImplementedError

    def _sequences(self, frame, targets=None):
        """``(codes, nums, lengths, target)``: one row per event, sequences back
        to back, plus an all-zero padding row. ``target`` is the next-event
        class code per step, ``IGNORE_INDEX`` where there is no loss."""
        inputs = frame.drop(columns=["sequence_id", "event_index"])
        codes, nums = _encode(self.processor_, inputs)
        codes = torch.cat([codes, codes.new_zeros(1, codes.shape[1])])
        nums = torch.cat([nums, nums.new_zeros(1, nums.shape[1])])
        lengths = frame.groupby("sequence_id", sort=False).size().to_numpy()
        target = None
        if targets is not None:
            target = targets.map({cls: i for i, cls in enumerate(self.classes_)})
            target = target.fillna(IGNORE_INDEX).to_numpy(dtype=np.int64)
            target[frame["event_index"].to_numpy() < self.min_position] = IGNORE_INDEX
            target = torch.from_numpy(np.r_[target, IGNORE_INDEX])
        return codes, nums, lengths, target

    def _training_batches(self, frame) -> list:
        codes, nums, lengths, target = self._sequences(frame, next_event_type(frame))
        return [
            (inputs, batch_target)
            for _, inputs, batch_target in _sequence_batches(
                codes, nums, lengths, target, self.batch_size
            )
        ]

    def fit(self, histories, eval_histories=None):
        self.classes_ = sorted(next_event_type(histories).dropna().unique().tolist())
        frame, _ = self._frame(histories)
        # Standardization from the training rows only; missing numerics get a flag.
        self.processor_ = _embedding_processor(add_missing_indicators=True).fit(
            frame.drop(columns=["sequence_id", "event_index"])
        )
        train = self._training_batches(frame)
        holdout = train[:1]  # keeps early stopping functional without eval data
        if eval_histories is not None:
            holdout = self._training_batches(self._frame(eval_histories)[0])

        network = self._network(self.processor_, len(self.classes_))
        logger = getattr(self, "logger", None)
        self.history_ = _fit_torch(
            network,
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
        self.network = network
        return self

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.network is None:
            raise RuntimeError("Model is not fitted.")
        frame, order = self._frame(histories)
        codes, nums, lengths, _ = self._sequences(frame)
        proba = torch.zeros(len(codes), len(self.classes_))
        self.network.eval()
        with torch.no_grad():
            for index, inputs, _ in _sequence_batches(
                codes, nums, lengths, None, self.batch_size
            ):
                # Padded steps land on the padding row, which is never read.
                proba[index] = torch.softmax(self.network(*inputs), dim=-1)
        rows = np.empty((len(histories), len(self.classes_)))
        rows[order] = proba[:-1].numpy()  # (sequence, event) order -> input rows
        return pd.DataFrame(rows, columns=self.classes_, index=histories.index)


class GRUNextEvent(_SequenceModel):
    """GRU over the event sequence.

    Step ``t`` reads the event's categorical fields (embedded), the log time
    gap, its sensor readings and the selected history feature groups
    (:func:`eventflow.processing.add_history_features`). The recurrent state
    carries the whole history, so there is no ``n_lags`` here.
    """

    # subsystem is a function of event_type (EDA), so it is left out.
    CATEGORICALS = (
        "event_type",
        "severity",
        "shift_code",
        "operator_group",
        "device_family",
        "firmware_channel",
    )

    def __init__(
        self,
        hidden: int = 128,
        layers: int = 2,
        emb_dim: int = 16,
        dropout: float = 0.2,
        min_position: int = 50,
        feature_groups: tuple[str, ...] = (),
        window_sizes: tuple[int, ...] = (10, 20, 50),
        epochs: int = 40,
        patience: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        schedule: str = "constant",
        grad_clip: float = 0.0,
        **params,
    ):
        self.hidden, self.layers, self.emb_dim, self.dropout = (
            hidden,
            layers,
            emb_dim,
            dropout,
        )
        super().__init__(
            min_position,
            feature_groups,
            window_sizes,
            epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            schedule,
            grad_clip,
        )
        self.params |= {
            "hidden": hidden,
            "layers": layers,
            "emb_dim": emb_dim,
            "dropout": dropout,
        } | params

    def _frame(self, histories):
        """Per-event inputs sorted by (sequence, event), plus the sort order:
        categorical fields, ``log_gap``, sensors and the history features.
        ``timestamp`` and ``subsystem`` are not inputs."""
        frame = add_history_features(
            histories,
            groups=self.feature_groups,
            window_sizes=self.window_sizes,
            classes=getattr(
                self, "classes_", None
            ),  # pin per-class columns once fitted
        )
        frame, order = _sorted_copy(frame)
        gap = frame.groupby("sequence_id", sort=False)["timestamp"].diff()
        frame = frame.drop(columns=["timestamp", "subsystem"], errors="ignore")
        frame["log_gap"] = np.log1p(gap.fillna(0.0).clip(lower=0.0))  # 0: first event
        for column in self.CATEGORICALS:
            frame[column] = frame[column].astype("string")  # severity/shift_code: int64
        return frame, order

    def _network(self, processor: DataProcessor, n_classes: int) -> _StepNet:
        sizes = [
            len(values) + 1 for values in processor.categorical_encoder_.categories_
        ]
        return _GRUNet(
            sizes,
            len(processor.numeric_columns_) + len(processor.missing_columns_),
            n_classes,
            self.emb_dim,
            self.hidden,
            self.layers,
            self.dropout,
        )


class TransformerNextEvent(_SequenceModel):
    """Causal transformer over the lag snapshot: one token per event, built
    from the same rows the MLP sees (lags, context, sensors, history
    features). ``numeric`` selects the tokenization of the numeric columns
    (see :class:`_TransformerNet`).
    """

    def __init__(
        self,
        d_model: int = 128,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        numeric: str = "linear",
        n_bins: int = 64,
        patch_len: int = 8,
        n_lags: int = 5,
        min_position: int = 50,
        context_only: bool = False,
        feature_groups: tuple[str, ...] = (),
        window_sizes: tuple[int, ...] = (10, 20, 50),
        lag_columns: tuple[str, ...] = ("event_type", "subsystem"),
        epochs: int = 40,
        patience: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        schedule: str = "constant",
        grad_clip: float = 0.0,
        **params,
    ):
        self.d_model, self.layers, self.heads, self.dropout = (
            d_model,
            layers,
            heads,
            dropout,
        )
        self.numeric, self.n_bins, self.patch_len = numeric, n_bins, patch_len
        self.n_lags, self.context_only = n_lags, context_only
        self.lag_columns = tuple(lag_columns)
        super().__init__(
            min_position,
            feature_groups,
            window_sizes,
            epochs,
            patience,
            batch_size,
            lr,
            weight_decay,
            schedule,
            grad_clip,
        )
        self.params |= {
            "d_model": d_model,
            "layers": layers,
            "heads": heads,
            "dropout": dropout,
            "numeric": numeric,
            "n_bins": n_bins,
            "patch_len": patch_len,
            "n_lags": n_lags,
            "context_only": context_only,
            "lag_columns": list(self.lag_columns),
        } | params

    def _frame(self, histories):
        """The lag snapshot as per-event rows, sorted by (sequence, event)."""
        frame = _snapshot(histories, self)
        frame["position"] = frame[
            "event_index"
        ]  # event_index is an input for the snapshot models
        frame["sequence_id"] = histories["sequence_id"].to_numpy()
        return _sorted_copy(frame)

    def _network(self, processor: DataProcessor, n_classes: int) -> _StepNet:
        sizes = [
            len(values) + 1 for values in processor.categorical_encoder_.categories_
        ]
        return _TransformerNet(
            sizes,
            len(processor.numeric_columns_) + len(processor.missing_columns_),
            n_classes,
            self.d_model,
            self.layers,
            self.heads,
            self.dropout,
            self.numeric,
            self.n_bins,
            self.patch_len,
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
