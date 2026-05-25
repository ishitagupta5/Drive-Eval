"""Regression detection across planner versions.

Given metric results from two planner versions (A = baseline, B = candidate),
flag scenarios/categories where B has regressed relative to A. We use:

    1. Mann-Whitney U for the distributional shift test.
    2. Bootstrapped CIs on the median for effect quantification and
       interpretability (CIs are easier to communicate than U statistics).

A regression is flagged when:
    - MWU p-value < alpha (default 0.05).
    - Effect size magnitude > min_effect (default 0.1).
    - The CIs of the two version medians do not overlap.

The triple gate is intentionally conservative: significance alone is noisy at
large sample sizes, so we require both effect-size and CI-separation criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .bootstrap import BootstrapResult, bootstrap_ci, cis_overlap
from .mann_whitney import MannWhitneyResult, mann_whitney_u


@dataclass
class RegressionReport:
    metric_name: str
    category: str
    version_a: str
    version_b: str
    mwu: MannWhitneyResult
    ci_a: BootstrapResult
    ci_b: BootstrapResult
    flagged: bool
    direction: str  # "regression", "improvement", or "no_change"

    def summary(self) -> str:
        return (
            f"[{self.category}/{self.metric_name}] "
            f"A median={self.ci_a.point_estimate:.3f} "
            f"({self.ci_a.lower:.3f}, {self.ci_a.upper:.3f}) | "
            f"B median={self.ci_b.point_estimate:.3f} "
            f"({self.ci_b.lower:.3f}, {self.ci_b.upper:.3f}) | "
            f"p={self.mwu.p_value:.4f} effect={self.mwu.effect_size:+.3f} "
            f"→ {self.direction}{' (FLAG)' if self.flagged else ''}"
        )


def detect_regressions(
    a_samples: Dict[Tuple[str, str], np.ndarray],
    b_samples: Dict[Tuple[str, str], np.ndarray],
    version_a: str = "A",
    version_b: str = "B",
    alpha: float = 0.05,
    min_effect: float = 0.1,
    confidence: float = 0.95,
    seed: int = 0,
    lower_is_better: Dict[str, bool] | None = None,
) -> List[RegressionReport]:
    """Run regression detection across all (metric, category) cells.

    Args:
        a_samples: dict keyed by (metric_name, category) -> array of per-scenario
            aggregate metric values for version A. NaNs filtered.
        b_samples: same structure for version B.
        version_a/b: names used in the report.
        alpha: MWU significance threshold.
        min_effect: minimum |rank-biserial| effect size to flag.
        confidence: bootstrap CI confidence level.
        lower_is_better: optional dict {metric_name: bool} controlling
            regression direction. Defaults assume lower jerk/lateral_deviation
            is better, higher TTC is better.
    """
    if lower_is_better is None:
        lower_is_better = {
            "ttc": False,
            "lateral_deviation": True,
            "longitudinal_jerk": True,
            "lateral_acceleration": True,
        }

    rng = np.random.default_rng(seed)
    reports: List[RegressionReport] = []
    keys = sorted(set(a_samples.keys()) | set(b_samples.keys()))

    for key in keys:
        metric_name, category = key
        a = a_samples.get(key, np.array([]))
        b = b_samples.get(key, np.array([]))
        a = a[np.isfinite(a)] if a.size else a
        b = b[np.isfinite(b)] if b.size else b

        if a.size < 5 or b.size < 5:
            # Not enough samples to make a call.
            continue

        mwu = mann_whitney_u(a, b)
        ci_a = bootstrap_ci(a, rng=rng, confidence=confidence)
        ci_b = bootstrap_ci(b, rng=rng, confidence=confidence)

        # Determine direction
        lib = lower_is_better.get(metric_name, True)
        if mwu.is_significant and abs(mwu.effect_size) >= min_effect:
            ci_separated = not cis_overlap(ci_a, ci_b)
            if not ci_separated:
                direction = "no_change"
                flagged = False
            elif lib and ci_b.point_estimate > ci_a.point_estimate:
                direction = "regression"
                flagged = True
            elif (not lib) and ci_b.point_estimate < ci_a.point_estimate:
                direction = "regression"
                flagged = True
            else:
                direction = "improvement"
                flagged = False
        else:
            direction = "no_change"
            flagged = False

        reports.append(RegressionReport(
            metric_name=metric_name,
            category=category,
            version_a=version_a,
            version_b=version_b,
            mwu=mwu,
            ci_a=ci_a,
            ci_b=ci_b,
            flagged=flagged,
            direction=direction,
        ))

    return reports
