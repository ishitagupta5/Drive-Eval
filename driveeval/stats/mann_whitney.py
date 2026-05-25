"""Mann-Whitney U test for two-sample comparison.

We implement the test directly (rather than calling scipy.stats.mannwhitneyu)
because:
    1. It documents exactly what we're computing for review.
    2. It lets us return an effect-size measure (rank-biserial correlation)
       alongside the p-value without re-walking the data.

The test is appropriate for comparing two planner versions' metric
distributions because:
    - It does not assume normality (AV metric distributions are skewed).
    - It uses ranks, so it's robust to outliers.
    - It tests for a stochastic shift between distributions, which is what
       we care about for regression detection.

For large samples (n_a, n_b > 20) we use a normal approximation with continuity
correction, which matches scipy's behavior in the same regime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class MannWhitneyResult:
    u_statistic: float
    p_value: float
    effect_size: float  # rank-biserial: in [-1, 1]
    n_a: int
    n_b: int

    @property
    def is_significant(self) -> bool:
        return self.p_value < 0.05


def _rank_with_ties(combined: np.ndarray) -> Tuple[np.ndarray, float]:
    """Assign average ranks to combined data; return ranks and tie-correction term."""
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(combined) + 1)

    # Average ranks within ties
    sorted_vals = combined[order]
    i = 0
    tie_term = 0.0  # sum of (t^3 - t) over tie groups, used in std correction
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            t = j - i + 1
            avg_rank = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            tie_term += t ** 3 - t
        i = j + 1
    return ranks, tie_term


def mann_whitney_u(a: np.ndarray, b: np.ndarray) -> MannWhitneyResult:
    """Two-sided Mann-Whitney U test for samples `a` and `b`.

    Returns U_a (the U statistic for sample a), the two-sided p-value, and a
    rank-biserial effect size.
    """
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float)
    b = b[np.isfinite(b)]

    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return MannWhitneyResult(u_statistic=float("nan"),
                                  p_value=float("nan"),
                                  effect_size=float("nan"),
                                  n_a=n_a, n_b=n_b)

    combined = np.concatenate([a, b])
    ranks, tie_term = _rank_with_ties(combined)
    ranks_a = ranks[:n_a]

    R_a = float(ranks_a.sum())
    U_a = R_a - n_a * (n_a + 1) / 2.0
    U_b = n_a * n_b - U_a

    # Use the smaller of U_a, U_b for the test statistic in the standard form
    U = min(U_a, U_b)

    # Normal approximation with continuity correction and tie adjustment
    mean_U = n_a * n_b / 2.0
    N = n_a + n_b
    var_U = (n_a * n_b / 12.0) * ((N + 1) - tie_term / (N * (N - 1)))
    if var_U <= 0:
        p_value = 1.0
    else:
        z = (U - mean_U - 0.5 * np.sign(U - mean_U)) / np.sqrt(var_U)
        # Two-sided p-value from standard normal
        p_value = 2.0 * (1.0 - _norm_cdf(abs(z)))
        p_value = float(min(max(p_value, 0.0), 1.0))

    # Rank-biserial effect size (Wendt 1972): rb = 1 - (2 U_min) / (n_a * n_b)
    # We want signed: positive means a tends to be larger than b.
    effect = 1.0 - (2.0 * U_b) / (n_a * n_b)

    return MannWhitneyResult(
        u_statistic=U_a,
        p_value=p_value,
        effect_size=float(effect),
        n_a=n_a,
        n_b=n_b,
    )


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using the Abramowitz & Stegun approximation."""
    # erf approximation A&S 7.1.26
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x) / np.sqrt(2)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-x * x)
    return float(0.5 * (1.0 + sign * y))
