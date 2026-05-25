"""Base class for behavioral metrics.

A Metric is a function from Scenario → MetricResult. MetricResult carries both
a per-frame value array (for fine-grained analysis) and an aggregate scalar
(median by default) used in cross-version comparisons.

The `defined` mask is critical: a metric that is undefined at a given frame
must report so explicitly rather than substituting a sentinel. This is what
lets the report builder identify metric blind spots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..scenarios.types import Scenario


@dataclass
class MetricResult:
    name: str
    scenario_id: str
    values: np.ndarray  # shape (n_frames,) — NaN where undefined
    defined: np.ndarray  # bool mask, shape (n_frames,)
    aggregate: float = field(default=float("nan"))
    extras: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Fraction of frames where the metric was defined."""
        if self.defined.size == 0:
            return 0.0
        return float(self.defined.mean())

    @property
    def num_defined(self) -> int:
        return int(self.defined.sum())

    @classmethod
    def empty(cls, name: str, scenario_id: str, n_frames: int) -> "MetricResult":
        return cls(
            name=name,
            scenario_id=scenario_id,
            values=np.full(n_frames, np.nan),
            defined=np.zeros(n_frames, dtype=bool),
        )


class Metric:
    """A metric is a callable that produces a MetricResult from a Scenario."""

    name: str = "metric"

    def compute(self, scenario: Scenario) -> MetricResult:
        raise NotImplementedError

    def __call__(self, scenario: Scenario) -> MetricResult:
        return self.compute(scenario)


def _aggregate_defined(values: np.ndarray, defined: np.ndarray) -> float:
    """Median of defined values, NaN if nothing is defined."""
    if not defined.any():
        return float("nan")
    return float(np.median(values[defined]))
