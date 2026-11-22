"""Next-event models: one shared target, one interface, every architecture here.

Each model consumes the **raw event histories** (the CSV-shaped DataFrame with
``sequence_id``, ``event_index``, ``timestamp``, ``event_type``, ...) and
implements::

    model.fit(histories, eval_histories=None)
    proba = model.predict_proba(histories)   # one probability row per event row

``predict_proba`` row ``t`` returns ``P(event_type[t+1] | events 0..t)`` of the
same sequence, including each sequence's last row — exactly the test-time
prediction. Because the interface speaks in raw histories, tabular models do
their own framing internally while sequence models (GRU, transformer, added
later) can skip it entirely; validation and training never care.

Training/evaluation orchestration lives in :mod:`eventflow.main`.

Causality is each model's responsibility: row ``t`` may depend on events
``0..t`` of its own sequence only, never on the future or on other sequences.
``tests/test_modeling.py`` guards this by mutation.
"""

import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from eventflow.processing import get_categorical_column_names
from eventflow.utils import SEED

# Raw, per-row context fields fed to tabular models as-is. Sensor columns are
# deliberately absent for now; they are the first dataset expansion step.
CONTEXT_COLUMNS: tuple[str, ...] = (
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
    """A model mapping an event history to a next-event distribution."""

    classes_: list[str]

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


# --- tabular representation ---
class LagSnapshotModel(NextEventModel):
    """Shared representation for tabular next-event models.

    Per-row snapshot of the recent history: the raw context fields plus the
    last ``n_lags`` event and subsystem identities (``*_lag_0`` is the current
    event; a lag with no history yet is defined as ``START``). This is a
    learned, feature-rich version of the previous-event baseline — the first
    rung of the feature ladder; every added feature group becomes an ablation.

    Parameters
    ----------
    n_lags:
        How many past events (and subsystems) to expose. ``n_lags=5`` gives
        the model a 5th-order Markov view of event identity.
    min_position:
        Drop training transitions before this ``event_index`` — the first
        ~50 positions have a different event mix (EDA) and test prefixes are
        all >= 90 events long.
    """

    def __init__(self, n_lags: int = 5, min_position: int = 50):
        self.n_lags = n_lags
        self.min_position = min_position

    def _build_features(self, histories: pd.DataFrame) -> pd.DataFrame:
        sdf, order = _sorted_copy(histories)
        grouped = sdf.groupby("sequence_id", sort=False)
        out = {column: sdf[column] for column in CONTEXT_COLUMNS if column in sdf}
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


# --- boosted-tree models ---
class CatBoostNextEvent(LagSnapshotModel):
    """Gradient-boosted trees (CatBoost) over the shared lag snapshot.

    ``MultiClass`` loss *is* multiclass Log Loss, matching the project metric,
    and CatBoost handles NaN and native categorical splits, so the snapshot
    goes in as built. Pass ``task_type="GPU"`` to use the cluster GPUs (the
    workstation driver 570.x runs it fine, verified); the default CPU mode is
    slower but portable.
    """

    def __init__(self, n_lags: int = 5, min_position: int = 50, **params):
        super().__init__(n_lags=n_lags, min_position=min_position)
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
        return self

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


class XGBoostNextEvent(LagSnapshotModel):
    """Gradient-boosted trees (XGBoost) over the shared lag snapshot.

    Same representation as :class:`CatBoostNextEvent`; the difference is the
    booster. XGBoost's ``hist`` tree method runs on CUDA (``device="cuda"``),
    which trains multiclass on the cluster GPUs in minutes instead of the
    ~hours CatBoost needs on contended CPUs. Falls back to CPU (with a
    warning) when no usable CUDA device is available — e.g. laptops.

    ``multi:softprob`` optimizes softmax Log Loss, matching the project
    metric; categoricals are passed natively (``enable_categorical``) as
    pandas ``category`` dtype.
    """

    def __init__(self, n_lags: int = 5, min_position: int = 50, **params):
        super().__init__(n_lags=n_lags, min_position=min_position)
        self.params: dict = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "device": "cuda",
            "tree_method": "hist",
            "n_estimators": 800,
            "learning_rate": 0.1,
            "max_depth": 6,
            "reg_lambda": 3.0,
            "early_stopping_rounds": 100,
            "enable_categorical": True,
            "random_state": SEED,
            "verbosity": 0,
        } | params
        self.model: XGBClassifier | None = None

    def _encode(self, features: pd.DataFrame) -> pd.DataFrame:
        """Copy with categorical columns as pandas ``category`` dtype."""
        encoded = features.copy()
        for column in get_categorical_column_names(encoded):
            encoded[column] = encoded[column].astype("category")
        return encoded

    def fit(self, histories, eval_histories=None):
        features, y, keep = self._labeled_transitions(histories)
        self.classes_ = sorted(y.dropna().unique().tolist())
        # xgboost >= 3 requires integer labels; keep a stable mapping.
        class_to_index = {cls: i for i, cls in enumerate(self.classes_)}
        y = y.map(class_to_index)

        eval_set = None
        if eval_histories is not None:
            eval_features, y_eval, eval_keep = self._labeled_transitions(eval_histories)
            eval_set = [
                (
                    self._encode(eval_features)[eval_keep],
                    y_eval[eval_keep].map(class_to_index),
                )
            ]

        params = dict(self.params)
        if eval_set is None:
            # early_stopping_rounds is a constructor option in xgboost >= 3
            # and requires an eval_set.
            params.pop("early_stopping_rounds", None)
        try:
            self.model = self._fit(params, features, y, keep, eval_set)
        except XGBoostError as exc:
            if params.get("device") != "cuda":
                raise
            warnings.warn(
                f"XGBoost CUDA fit failed ({exc}); retrying on CPU.", stacklevel=2
            )
            params["device"] = "cpu"
            self.model = self._fit(params, features, y, keep, eval_set)
        return self

    def _fit(self, params, features, y, keep, eval_set):
        model = XGBClassifier(**params)
        model.fit(
            self._encode(features)[keep],
            y[keep],
            eval_set=eval_set,
            verbose=False,
        )
        return model

    def predict_proba(self, histories: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        raw = self.model.predict_proba(self._encode(self._build_features(histories)))
        proba = pd.DataFrame(
            raw,
            columns=[self.classes_[int(c)] for c in self.model.classes_],
            index=histories.index,
        )
        proba = proba.reindex(columns=self.classes_, fill_value=1e-9)
        return proba.div(proba.sum(axis=1), axis=0)


# --- registry ---
MODEL_REGISTRY: dict[str, type[NextEventModel]] = {
    "marginal": MarginalModel,
    "previous_event": PreviousEventModel,
    "catboost": CatBoostNextEvent,
    "xgboost": XGBoostNextEvent,
}


def make_model(name: str, **kwargs) -> NextEventModel:
    """Instantiate a registered model by name (used by the main CLI)."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
