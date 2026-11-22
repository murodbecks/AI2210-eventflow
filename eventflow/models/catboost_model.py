"""CatBoost next-event classifier.

Rationale for the defaults:
- ``MultiClass`` loss *is* multiclass Log Loss, matching the project metric.
- No class weights: Log Loss is a proper scoring rule, so training on the raw
  distribution keeps probabilities calibrated.
- No imputation/scaling/one-hot: CatBoost handles NaN in numeric features
  natively and applies ordered target statistics to categorical features
  leak-safely, so the raw causal feature frame goes in untouched.
"""

import json
import os
import warnings
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, CatBoostError, Pool
from pandas.api.types import is_string_dtype

from eventflow.models.base import NextEventModel
from eventflow.utils import SEED

DEFAULT_PARAMS: dict = {
    "loss_function": "MultiClass",
    "eval_metric": "MultiClass",
    "iterations": 3000,
    # Stop once the eval loss has not improved for this many trees; only used
    # when an eval set is passed to fit (ignored otherwise).
    "early_stopping_rounds": 100,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "random_seed": SEED,
    "verbose": False,
    "thread_count": -1,
    # "auto" resolves to GPU when a CUDA device is visible to CatBoost,
    # falling back to CPU otherwise (login nodes, driver mismatch, ...).
    "task_type": "auto",
}

MISSING_CATEGORY = "__MISSING__"


def prepare_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Copy X, making categorical columns NaN-safe strings for CatBoost."""
    prepared = X.copy()
    cat_features = [
        column
        for column in prepared.columns
        if is_string_dtype(prepared[column])
        or isinstance(prepared[column].dtype, pd.CategoricalDtype)
    ]
    for column in cat_features:
        prepared[column] = (
            prepared[column].astype("string").fillna(MISSING_CATEGORY).astype(str)
        )
    return prepared, cat_features


def _jsonable(value) -> bool:
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True


def resolve_thread_count(thread_count: int) -> int:
    """Map ``-1`` to the CPUs this process may run on.

    CatBoost's own ``-1`` counts every core of the machine, which on a shared
    Slurm node is far more than the job's allocation and makes parallel array
    tasks fight over cores. The CPU affinity mask respects the allocation.
    """
    if thread_count != -1:
        return thread_count
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS / Windows
        return -1


def gpu_allocated() -> bool:
    """Whether a visible GPU is ours to use.

    Outside Slurm, anything visible is fair game. Inside a Slurm job, only
    GPUs requested with ``--gres`` count: this cluster does not hide the
    node's other GPUs, so a job without an allocation would otherwise borrow
    one that belongs to someone else's job.
    """
    if "SLURM_JOB_ID" not in os.environ:
        return True
    return os.environ.get("SLURM_GPUS_ON_NODE", "0") not in ("", "0")


def resolve_task_type(task_type: str) -> str:
    """Map ``"auto"`` to GPU when an allocated CUDA device is visible, else CPU."""
    if task_type != "auto":
        return task_type
    if not gpu_allocated():
        return "CPU"
    try:
        from catboost.utils import get_gpu_device_count

        return "GPU" if get_gpu_device_count() > 0 else "CPU"
    except Exception:  # noqa: BLE001 - detection must never crash training
        return "CPU"


class CatBoostNextEvent(NextEventModel):
    """Thin wrapper around :class:`CatBoostClassifier` for next-event prediction."""

    def __init__(self, **params):
        self.params = DEFAULT_PARAMS | params
        self.model: CatBoostClassifier | None = None
        self.classes_: list[str] = []
        self.task_type_resolved_: str = ""
        # Index of the best tree on the eval set (0-based); with no eval set it
        # is the last tree. Number of trees kept = best_iteration_ + 1.
        self.best_iteration_: int | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_eval: pd.DataFrame | None = None,
        y_eval: pd.Series | None = None,
    ) -> "CatBoostNextEvent":
        self.classes_ = sorted(pd.unique(y.dropna()).tolist())
        prepared, cat_features = prepare_frame(X)

        params = dict(self.params)
        task_type = resolve_task_type(params.pop("task_type", "auto"))
        params["thread_count"] = resolve_thread_count(params.get("thread_count", -1))
        eval_set = None
        if X_eval is not None and y_eval is not None and len(X_eval) > 0:
            eval_prepared, eval_cats = prepare_frame(X_eval)
            if eval_cats != cat_features:
                eval_prepared = eval_prepared[prepared.columns]
            eval_set = Pool(
                eval_prepared,
                label=y_eval.astype(str).to_numpy(),
                cat_features=cat_features,
            )
        else:
            params.pop("early_stopping_rounds", None)

        train_pool = Pool(
            prepared, label=y.astype(str).to_numpy(), cat_features=cat_features
        )
        try:
            self.model = CatBoostClassifier(**params, task_type=task_type)
            self.model.fit(
                train_pool,
                eval_set=eval_set,
                use_best_model=eval_set is not None,
                verbose=False,
            )
            self.task_type_resolved_ = task_type
        except CatBoostError as exc:
            if task_type != "GPU":
                raise
            warnings.warn(
                f"CatBoost GPU fit failed ({exc}); retrying on CPU.", stacklevel=2
            )
            self.model = CatBoostClassifier(**params, task_type="CPU")
            self.model.fit(
                train_pool,
                eval_set=eval_set,
                use_best_model=eval_set is not None,
                verbose=False,
            )
            self.task_type_resolved_ = "CPU"
        best = self.model.get_best_iteration()
        self.best_iteration_ = (
            int(best) if best is not None else self.model.tree_count_ - 1
        )
        return self

    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        """Save the CatBoost model (``.cbm``) plus a JSON sidecar of metadata.

        The sidecar keeps the global class list (which may include classes the
        booster never saw) so a reloaded model predicts the same columns.
        ``extra`` (JSON-serialisable) is stored under the sidecar's ``extra``
        key, e.g. the run id and feature config.
        """
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        meta = {
            "classes": self.classes_,
            "params": {k: v for k, v in self.params.items() if _jsonable(v)},
            "task_type_resolved": self.task_type_resolved_,
            "best_iteration": self.best_iteration_,
            "extra": extra or {},
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CatBoostNextEvent":
        """Load a model written by :meth:`save`."""
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        wrapper = cls(**meta["params"])
        wrapper.model = CatBoostClassifier()
        wrapper.model.load_model(str(path))
        wrapper.classes_ = list(meta["classes"])
        wrapper.task_type_resolved_ = meta.get("task_type_resolved", "")
        wrapper.best_iteration_ = meta.get("best_iteration")
        return wrapper

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        prepared, _ = prepare_frame(X)
        raw = self.model.predict_proba(prepared)
        model_classes = [str(c) for c in self.model.classes_]

        proba = pd.DataFrame(raw, columns=model_classes, index=X.index)
        # Guard: if a global class never appeared in fit labels, keep the
        # column (tiny floor) so downstream log loss never sees zeros.
        proba = proba.reindex(columns=self.classes_, fill_value=1e-9)
        proba = proba.div(proba.sum(axis=1), axis=0)
        return proba

    def feature_importance(self) -> pd.Series:
        """Prediction-values feature importance, sorted descending."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        names = self.model.feature_names_
        importance = self.model.get_feature_importance()
        return (
            pd.Series(importance, index=names)
            .sort_values(ascending=False)
            .rename("importance")
        )
