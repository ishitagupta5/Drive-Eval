"""Structured evaluation report builder.

Two analyses are produced:

1. **Metric coverage gaps**: per (metric, category), the mean fraction of
   frames where the metric was defined. When this falls below the category's
   declared `applicability_threshold` (see scenarios/categories.py), the
   metric is flagged as a *blind spot* for that category.

2. **Signal improvement recommendations**: for each flagged blind spot, the
   builder emits a structured recommendation describing what kind of
   replacement or augmentation signal would close the gap.

The report is emitted as both JSON (machine-readable for downstream tooling)
and plain text (for inclusion in evaluation summaries).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from ..db.store import EvaluationStore
from ..scenarios.categories import CATEGORY_METADATA
from ..scenarios.types import ScenarioCategory


@dataclass
class CoverageEntry:
    metric: str
    category: str
    mean_coverage: float
    n_scenarios: int
    threshold: float
    is_blind_spot: bool


@dataclass
class BlindSpotFinding:
    metric: str
    category: str
    mean_coverage: float
    threshold: float
    severity: str  # "high", "medium", "low"
    recommendation: str


@dataclass
class CoverageReport:
    version: str
    entries: List[CoverageEntry] = field(default_factory=list)
    blind_spots: List[BlindSpotFinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "entries": [asdict(e) for e in self.entries],
            "blind_spots": [asdict(b) for b in self.blind_spots],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_text(self) -> str:
        lines = [f"Coverage report for version: {self.version}", "=" * 60]
        for e in self.entries:
            tag = " BLIND SPOT" if e.is_blind_spot else ""
            lines.append(
                f"  {e.metric:24s}  {e.category:42s}  "
                f"cov={e.mean_coverage:.2f} (thr={e.threshold:.2f}, n={e.n_scenarios}){tag}"
            )
        if self.blind_spots:
            lines.append("")
            lines.append("Blind spots and recommendations")
            lines.append("-" * 60)
            for b in self.blind_spots:
                lines.append(
                    f"  [{b.severity.upper():>6}] {b.metric} / {b.category}"
                )
                lines.append(f"           coverage={b.mean_coverage:.2f} (threshold={b.threshold:.2f})")
                lines.append(f"           → {b.recommendation}")
        return "\n".join(lines)


# Recommendations are keyed by (metric, category). Defaults handle the common
# case; specific (metric, category) combinations get bespoke recommendations
# tied to the underlying analytical limitation.
_RECOMMENDATIONS: Dict[tuple[str, Optional[str]], str] = {
    ("ttc", "highway_lc_high_curvature"): (
        "TTC is undefined when the target lane is empty. Augment with a "
        "lane-change-relative deceleration headroom (DH) metric defined "
        "over both source and target lanes simultaneously."
    ),
    ("lateral_deviation", "highway_lc_high_curvature"): (
        "Reference centerline is ambiguous during the lateral transition. "
        "Introduce a maneuver-aware lateral deviation that blends source "
        "and target centerlines weighted by the planner's commit confidence."
    ),
    ("longitudinal_jerk", "highway_lc_high_curvature"): (
        "Jerk is low under hesitation patterns that are still uncomfortable. "
        "Augment with a hesitation index that detects sign-flips in lateral "
        "velocity during committed lane changes."
    ),
    ("ttc", "parking_maneuver"): (
        "TTC is degenerate at near-zero speeds; substitute a minimum-clearance "
        "distance metric for parking categories."
    ),
    ("ttc", "urban_four_way_stop"): (
        "TTC undefined when ego is stationary. Use a yield-violation indicator "
        "and time-since-stop instead."
    ),
}

_DEFAULT_RECOMMENDATION = (
    "Metric coverage is below the per-category threshold. Investigate whether "
    "the metric's preconditions are systematically unmet in this category and "
    "either augment with a category-specific signal or expand the simulation "
    "set so the metric is exercised."
)


def _severity(mean_cov: float, threshold: float) -> str:
    delta = threshold - mean_cov
    if delta > 0.25:
        return "high"
    if delta > 0.1:
        return "medium"
    return "low"


def build_coverage_report(store: EvaluationStore, version: str) -> CoverageReport:
    """Build the coverage report for a single planner version."""
    report = CoverageReport(version=version)

    for metric, category, mean_cov, n in store.query_coverage(version=version):
        try:
            cat = ScenarioCategory(category)
        except ValueError:
            continue
        meta = CATEGORY_METADATA.get(cat, {})
        threshold = float(meta.get("applicability_threshold", 0.7))
        expected = meta.get("expected_metrics", [])

        # Only flag if metric is expected to be defined in this category.
        is_blind = (metric in expected) and (mean_cov < threshold)

        report.entries.append(CoverageEntry(
            metric=metric,
            category=category,
            mean_coverage=mean_cov,
            n_scenarios=n,
            threshold=threshold,
            is_blind_spot=is_blind,
        ))

        if is_blind:
            rec = _RECOMMENDATIONS.get(
                (metric, category), _DEFAULT_RECOMMENDATION
            )
            report.blind_spots.append(BlindSpotFinding(
                metric=metric,
                category=category,
                mean_coverage=mean_cov,
                threshold=threshold,
                severity=_severity(mean_cov, threshold),
                recommendation=rec,
            ))

    # Sort entries for stable output
    report.entries.sort(key=lambda e: (e.metric, e.category))
    report.blind_spots.sort(key=lambda b: (b.severity != "high",
                                            b.severity != "medium",
                                            b.metric, b.category))
    return report
