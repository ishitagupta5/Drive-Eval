"""Report builder for coverage gaps and blind spots."""

from .builder import (
    BlindSpotFinding,
    CoverageEntry,
    CoverageReport,
    build_coverage_report,
)

__all__ = [
    "BlindSpotFinding",
    "CoverageEntry",
    "CoverageReport",
    "build_coverage_report",
]
