"""Next-event models: one shared target, one interface, every architecture here.

Each model consumes the **raw event histories** (the CSV-shaped DataFrame with
``sequence_id``, ``event_index``, ``timestamp``, ``event_type``, ...) and
implements::

    model.fit(histories, eval_histories=None)
    proba = model.predict_proba(histories)   # one probability row per event row

``predict_proba`` row ``t`` returns ``P(event_type[t+1] | events 0..t)`` of the
same sequence, including each sequence's last row — exactly the test-time
prediction. Because the interface speaks in raw histories, tabular models do
their own framing internally while sequence models (transformer, added
later) can skip it entirely; validation and training never care.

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

from eventflow.processing import DataProcessor, get_categorical_column_names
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
    added feature group becomes an ablation. Sensor columns are deliberately
    absent for now (the next dataset-expansion step).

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
    """

    def __init__(
        self,
        n_lags: int = 5,
        min_position: int = 50,
        context_only: bool = False,
        **params,
    ):
        self.n_lags = n_lags
        self.min_position = min_position
        self.context_only = context_only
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
        for k in range(self.n_lags):
            out[f"event_lag_{k}"] = grouped["event_type"].shift(k).fillna(START_TOKEN)
            if "subsystem" in sdf:
                out[f"subsystem_lag_{k}"] = (
                    grouped["subsystem"].shift(k).fillna(START_TOKEN)
                )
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
        features, y, keep = self._labeled_transitions(histories)
        self.classes_ = sorted(y.dropna().unique().tolist())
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
) -> dict:
    """Train ``network`` on the best available device; return per-step history.

    ``history_`` records one train loss per batch (step = batch index) and
    the holdout cross-entropy per epoch (``holdout_steps`` marks the batch
    step of each epoch end). Holdout loss drives early stopping and
    best-weight restore. ``logger(payload, step)``, when given, receives the
    same values live.
    """
    device = torch.device("cuda" if IS_GPU_AVAILABLE else "cpu")
    network.to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=lr, weight_decay=weight_decay
    )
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
            optimizer.step()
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
        self.params: dict = {
            "n_lags": n_lags,
            "context_only": context_only,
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

    def _snapshot(self, histories: pd.DataFrame) -> pd.DataFrame:
        """The CatBoost lag snapshot (shared representation, see that class)."""
        return CatBoostNextEvent(
            n_lags=self.n_lags,
            min_position=self.min_position,
            context_only=self.context_only,
        )._build_features(histories)

    def fit(self, histories, eval_histories=None):
        y = next_event_type(histories)
        self.classes_ = sorted(y.dropna().unique().tolist())
        class_to_index = {cls: i for i, cls in enumerate(self.classes_)}
        keep = (
            y.notna() & (histories["event_index"].to_numpy() >= self.min_position)
        ).to_numpy()

        snapshot = self._snapshot(histories)[keep]
        # Embedding-ready encoding via the shared DataProcessor: ordinal codes
        # for categoricals, median-imputed + z-scored numerics — fitted on the
        # training rows only.
        self.processor_ = DataProcessor(
            numerical_imputer="simple",
            scaler="standard",
            categorical_imputer="constant",
            categorical_encoder="ordinal",
        ).fit(snapshot)
        x_cat, x_num = self._encode(snapshot)
        target = torch.from_numpy(y[keep].map(class_to_index).to_numpy(dtype=np.int64))
        holdout_batches = []
        if eval_histories is not None:
            y_eval = next_event_type(eval_histories)
            keep_eval = (
                y_eval.notna()
                & (eval_histories["event_index"].to_numpy() >= self.min_position)
            ).to_numpy()
            eval_cat, eval_num = self._encode(self._snapshot(eval_histories)[keep_eval])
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

    def _encode(self, frame: pd.DataFrame) -> tuple:
        """Frame -> (embedding codes, numeric matrix) via the fitted processor.

        Ordinal codes shift by +1 and clip at 0, so 0 means unseen/missing
        and 1..k are known categories — the ``nn.Embedding`` convention.
        """
        encoded = self.processor_.transform(frame)
        codes = np.clip(
            encoded[self.processor_.categorical_columns_].to_numpy(dtype=np.float64)
            + 1.0,
            0.0,
            None,
        ).astype(np.int64)
        numeric = encoded[self.processor_.numeric_columns_].to_numpy(dtype=np.float32)
        return torch.from_numpy(codes), torch.from_numpy(numeric)

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.network is None:
            raise RuntimeError("Model is not fitted.")
        x_cat, x_num = self._encode(self._snapshot(histories))
        self.network.eval()
        with torch.no_grad():
            logits = self.network(x_cat, x_num)
        proba = torch.softmax(logits, dim=1).numpy()
        return pd.DataFrame(proba, columns=self.classes_, index=histories.index)


MODEL_REGISTRY: dict[str, type[NextEventModel]] = {
    "marginal": MarginalModel,
    "previous_event": PreviousEventModel,
    "catboost": CatBoostNextEvent,
    "mlp": MLPNextEvent,
}


def make_model(name: str, **kwargs) -> NextEventModel:
    """Instantiate a registered model by name (used by the main CLI)."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
