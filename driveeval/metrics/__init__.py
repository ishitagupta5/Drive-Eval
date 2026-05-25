"""Behavioral metrics for driving evaluation."""

from .base import Metric, MetricResult
from .comfort import LateralAcceleration, LongitudinalJerk
from .lateral import LateralDeviation
from .ttc import TimeToCollision


def default_metrics() -> list[Metric]:
    """The standard metric stack used across all categories."""
    return [TimeToCollision(), LateralDeviation(), LongitudinalJerk()]


__all__ = [
    "LateralAcceleration",
    "LateralDeviation",
    "LongitudinalJerk",
    "Metric",
    "MetricResult",
    "TimeToCollision",
    "default_metrics",
]
