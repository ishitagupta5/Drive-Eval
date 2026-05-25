"""Bootstrapped confidence intervals.

We use the percentile bootstrap: resample with replacement, compute the
statistic on each resample, and take percentile cuts of the resampled
distribution. This is robust to non-normal metric distributions, which is the
common case for AV metrics (TTC is right-skewed, jerk is heavy-tailed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class BootstrapResult:
    point_estimate: float
    lower: float
    upper: float
    confidence: float  # e.g., 0.95
    n_resamples: int
    statistic_name: str = "median"


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
    statistic_name: str = "median",
) -> BootstrapResult:
    """Compute a percentile bootstrap CI for `statistic(data)`.

    Args:
        data: 1D array of metric values (NaNs should be filtered upstream).
        statistic: function from array to scalar (default: median).
        n_resamples: number of bootstrap resamples.
        confidence: e.g., 0.95 for a 95% CI.
        rng: optional numpy Generator for determinism.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        return BootstrapResult(
            point_estimate=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            confidence=confidence,
            n_resamples=n_resamples,
            statistic_name=statistic_name,
        )

    point = float(statistic(data))
    n = data.size
    # Vectorized resample: shape (n_resamples, n)
    indices = rng.integers(0, n, size=(n_resamples, n))
    samples = data[indices]
    # Apply statistic row-wise
    if statistic is np.median:
        stats = np.median(samples, axis=1)
    elif statistic is np.mean:
        stats = np.mean(samples, axis=1)
    else:
        stats = np.array([statistic(row) for row in samples])

    alpha = (1.0 - confidence) / 2.0
    lower = float(np.quantile(stats, alpha))
    upper = float(np.quantile(stats, 1.0 - alpha))

    return BootstrapResult(
        point_estimate=point,
        lower=lower,
        upper=upper,
        confidence=confidence,
        n_resamples=n_resamples,
        statistic_name=statistic_name,
    )


def cis_overlap(a: BootstrapResult, b: BootstrapResult) -> bool:
    """True iff the two CIs overlap (i.e., no significant difference)."""
    if not (np.isfinite(a.lower) and np.isfinite(b.upper)):
        return True  # Conservative: treat undefined as no-evidence-of-difference.
    return not (a.upper < b.lower or b.upper < a.lower)
