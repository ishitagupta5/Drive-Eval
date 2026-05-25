#!/usr/bin/env python3
"""End-to-end DriveEval run: generate scenarios, evaluate, compare, report.

Usage:
    python scripts/run_eval.py [--n-per-category N] [--db PATH]

For a quick smoke run:
    python scripts/run_eval.py --n-per-category 20

For the full 50K+ sweep on a beefy machine:
    python scripts/run_eval.py --n-per-category 4500
    # 4500 × 12 categories ≈ 54,000 scenarios.
"""

import argparse
import logging
from pathlib import Path

from driveeval.db.store import open_or_create
from driveeval.harness.planner import all_versions
from driveeval.harness.runner import fetch_samples_by_version, run_evaluation
from driveeval.reports.builder import build_coverage_report
from driveeval.scenarios.generator import generate_scenarios
from driveeval.stats.regression import detect_regressions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-category", type=int, default=50,
                        help="Scenarios per category (12 categories total).")
    parser.add_argument("--db", default="results/eval.db",
                        help="SQLite DB path for results.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    Path("results").mkdir(parents=True, exist_ok=True)
    store = open_or_create(args.db)

    print(f"Generating scenarios (n_per_category={args.n_per_category}, seed={args.seed})...")
    scenarios = generate_scenarios(n_per_category=args.n_per_category, seed=args.seed)

    print("Running metric evaluation across all planner versions...")
    summary = run_evaluation(scenarios, versions=all_versions(), store=store)
    print(summary)
    print()

    print("=" * 70)
    print("Coverage report (baseline)")
    print("=" * 70)
    cov = build_coverage_report(store, version="v1_baseline")
    print(cov.to_text())
    print()

    print("=" * 70)
    print("Regression detection: v1_baseline → v2_aggressive")
    print("=" * 70)
    a = fetch_samples_by_version(store, ["ttc", "lateral_deviation", "longitudinal_jerk"],
                                  "v1_baseline")
    b = fetch_samples_by_version(store, ["ttc", "lateral_deviation", "longitudinal_jerk"],
                                  "v2_aggressive")
    reports = detect_regressions(a, b, version_a="v1_baseline", version_b="v2_aggressive")
    for r in reports:
        print(r.summary())
    flagged = sum(1 for r in reports if r.flagged)
    print()
    print(f"Flagged {flagged} of {len(reports)} (metric, category) cells.")
    print()

    print("=" * 70)
    print("Regression detection: v1_baseline → v2_hesitant")
    print("=" * 70)
    print("(Demonstrates the comfort-metric blind spot: jerk often does NOT flag.)")
    print()
    c = fetch_samples_by_version(store, ["longitudinal_jerk"], "v2_hesitant")
    reports2 = detect_regressions(
        {("longitudinal_jerk", k): v for (m, k), v in a.items() if m == "longitudinal_jerk"},
        {("longitudinal_jerk", k): v for (m, k), v in c.items() if m == "longitudinal_jerk"},
        version_a="v1_baseline",
        version_b="v2_hesitant",
    )
    for r in reports2:
        print(r.summary())

    store.close()
    print(f"\nResults persisted to {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
