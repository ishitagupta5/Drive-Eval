"""SQLite-backed result store."""

from .store import EvaluationStore, open_or_create

__all__ = ["EvaluationStore", "open_or_create"]
