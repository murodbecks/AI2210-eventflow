"""Next-event model wrappers implementing the shared NextEventModel interface."""

from eventflow.models.base import NextEventModel, SequenceContext
from eventflow.models.catboost_model import CatBoostNextEvent
from eventflow.models.sequence import RecurrentNextEvent

__all__ = [
    "CatBoostNextEvent",
    "NextEventModel",
    "RecurrentNextEvent",
    "SequenceContext",
]
