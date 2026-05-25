"""Simulation harness: runs metric evaluation across scenarios x versions.

Designed to be invoked from the CLI; the main entry point is `run_evaluation`.
Results are persisted to SQLite via driveeval.db.store so downstream analysis
(regression detection, report building) can query them.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from ..db.store import EvaluationStore
from ..metrics import Metric, default_metrics
from ..scenarios.types import Scenario
from .planner import PlannerVersion, all_versions

logger = logging.getLogger(__name__)


@dataclass
class RunSummary:
    n_scenarios: int
    n_versions: int
    n_metrics: int
    elapsed_seconds: float
    db_path: str

    def __str__(self) -> str:
        return (
            f"Evaluated {self.n_scenarios:,} scenarios × {self.n_versions} versions × "
            f"{self.n_metrics} metrics in {self.elapsed_seconds:.1f}s → {self.db_path}"
        )


def run_evaluation(
    scenarios: Iterable[Scenario],
    versions: List[PlannerVersion] | None = None,
    metrics: List[Metric] | None = None,
    store: EvaluationStore | None = None,
    progress_every: int = 500,
) -> RunSummary:
    """Run the full sweep: every scenario × every version × every metric.

    Each metric result is persisted with (scenario_id, category, version, metric,
    aggregate, coverage). The full per-frame arrays are not stored to keep the
    DB compact; aggregates are sufficient for regression/coverage analysis.
    """
    versions = versions or all_versions()
    metrics = metrics or default_metrics()
    store = store or EvaluationStore.in_memory()

    start = time.time()
    n_scenarios = 0
    store.ensure_schema()

    for scenario in scenarios:
        n_scenarios += 1
        for version in versions:
            modified = version.apply(scenario)
            for metric in metrics:
                result = metric.compute(modified)
                store.insert_result(
                    scenario_id=scenario.scenario_id,
                    category=scenario.category.value,
                    version=version.name,
                    metric=metric.name,
                    aggregate=result.aggregate,
                    coverage=result.coverage,
                    n_defined=result.num_defined,
                    n_frames=scenario.num_frames,
                )

        if progress_every and n_scenarios % progress_every == 0:
            logger.info("processed %s scenarios", n_scenarios)

    store.commit()
    elapsed = time.time() - start
    return RunSummary(
        n_scenarios=n_scenarios,
        n_versions=len(versions),
        n_metrics=len(metrics),
        elapsed_seconds=elapsed,
        db_path=store.path,
    )


def fetch_samples_by_version(
    store: EvaluationStore, metric_names: List[str], version: str
) -> dict[tuple[str, str], np.ndarray]:
    """Pull (metric, category) → array of per-scenario aggregates."""
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    rows = store.query_aggregates(version=version, metric_names=metric_names)
    for metric_name, category, aggregate in rows:
        out[(metric_name, category)].append(aggregate)
    return {k: np.array(v, dtype=float) for k, v in out.items()}
