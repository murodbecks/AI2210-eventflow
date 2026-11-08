"""Next-event model wrappers implementing the shared NextEventModel interface."""

from eventflow.models.base import NextEventModel
from eventflow.models.catboost_model import CatBoostNextEvent

__all__ = ["CatBoostNextEvent", "NextEventModel"]
