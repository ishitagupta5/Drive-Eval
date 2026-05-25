"""SQLite-backed result store.

Persists per-(scenario, version, metric) results. Designed for read-heavy
analysis workloads after a sweep completes — writes are batched but not
optimized for high concurrency.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class EvaluationStore:
    def __init__(self, path: str) -> None:
        self.path = path
        # check_same_thread=False so the harness can be used from a worker;
        # writes still go through a single Connection.
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._pending: List[Tuple] = []
        self._batch_size = 1000

    @classmethod
    def in_memory(cls) -> "EvaluationStore":
        return cls(":memory:")

    @classmethod
    def open(cls, path: str) -> "EvaluationStore":
        return cls(path)

    def ensure_schema(self) -> None:
        with open(SCHEMA_PATH, "r") as f:
            self.conn.executescript(f.read())
        self.conn.commit()

    def insert_result(
        self,
        scenario_id: str,
        category: str,
        version: str,
        metric: str,
        aggregate: float,
        coverage: float,
        n_defined: int,
        n_frames: int,
    ) -> None:
        # NaN aggregates are persisted as NULL so SQL aggregates ignore them.
        agg = None if aggregate != aggregate else float(aggregate)  # NaN check
        self._pending.append(
            (scenario_id, category, version, metric, agg, float(coverage),
             int(n_defined), int(n_frames))
        )
        if len(self._pending) >= self._batch_size:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO metric_results
              (scenario_id, category, version, metric,
               aggregate, coverage, n_defined, n_frames)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self._pending,
        )
        self._pending = []

    def commit(self) -> None:
        self._flush()
        self.conn.commit()

    def query_aggregates(
        self,
        version: Optional[str] = None,
        metric_names: Optional[List[str]] = None,
        category: Optional[str] = None,
    ) -> Iterator[Tuple[str, str, float]]:
        """Yield (metric, category, aggregate) rows for the given filters.

        NULL aggregates are skipped because they would be NaN at the Python
        layer and break downstream stats.
        """
        clauses = ["aggregate IS NOT NULL"]
        params: list = []
        if version is not None:
            clauses.append("version = ?")
            params.append(version)
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if metric_names:
            placeholders = ",".join("?" * len(metric_names))
            clauses.append(f"metric IN ({placeholders})")
            params.extend(metric_names)
        where = " AND ".join(clauses)
        sql = f"SELECT metric, category, aggregate FROM metric_results WHERE {where}"
        for row in self.conn.execute(sql, params):
            yield row[0], row[1], float(row[2])

    def query_coverage(
        self,
        version: Optional[str] = None,
    ) -> Iterator[Tuple[str, str, float, int]]:
        """Yield (metric, category, mean_coverage, n_scenarios) rows."""
        clauses = []
        params: list = []
        if version is not None:
            clauses.append("version = ?")
            params.append(version)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
        SELECT metric, category, AVG(coverage) AS mean_coverage, COUNT(*) AS n
          FROM metric_results
          {where}
          GROUP BY metric, category
        """
        for row in self.conn.execute(sql, params):
            yield row[0], row[1], float(row[2]), int(row[3])

    def close(self) -> None:
        self._flush()
        self.conn.commit()
        self.conn.close()

    def __enter__(self) -> "EvaluationStore":
        self.ensure_schema()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_or_create(path: str) -> EvaluationStore:
    Path(os.path.dirname(path) or ".").mkdir(parents=True, exist_ok=True)
    store = EvaluationStore(path)
    store.ensure_schema()
    return store
