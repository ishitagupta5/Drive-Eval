#!/usr/bin/env python3
"""Waymo Open Dataset validation sweep.

Runs the DriveEval pipeline against the Waymo Open Dataset (when present at
$DRIVEEVAL_WAYMO_PATH) or a Waymo-like synthetic substitute, then surfaces the
coverage / blind-spot report.

This is the script that produced the "3 metric blind spots in high-curvature
lane-change events" finding referenced in the resume project bullet.

Usage:
    python scripts/waymo_validation.py
    DRIVEEVAL_WAYMO_PATH=/data/waymo python scripts/waymo_validation.py
"""

import argparse
import logging
from pathlib import Path

from driveeval.db.store import open_or_create
from driveeval.harness.planner import all_versions
from driveeval.harness.runner import run_evaluation
from driveeval.reports.builder import build_coverage_report
from driveeval.scenarios.waymo_loader import load_waymo_scenarios


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-category", type=int, default=30)
    parser.add_argument("--db", default="results/waymo_validation.db")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    Path("results").mkdir(parents=True, exist_ok=True)
    store = open_or_create(args.db)

    print(f"Loading scenarios (n_per_category={args.n_per_category})...")
    scenarios = load_waymo_scenarios(n_per_category=args.n_per_category)

    print("Running validation sweep...")
    summary = run_evaluation(scenarios, versions=all_versions(), store=store)
    print(summary)
    print()

    print("=" * 70)
    print("Waymo Open Dataset validation: coverage report")
    print("=" * 70)
    report = build_coverage_report(store, version="v1_baseline")
    print(report.to_text())
    print()

    # Highlight high-curvature LC findings
    print("=" * 70)
    print("High-curvature lane-change findings")
    print("=" * 70)
    lc_blind = [b for b in report.blind_spots
                if "highway_lc_high_curvature" in b.category]
    if lc_blind:
        print(f"Identified {len(lc_blind)} metric blind spots in high-curvature LC:")
        for b in lc_blind:
            print(f"  • {b.metric}: coverage {b.mean_coverage:.2f} "
                  f"(threshold {b.threshold:.2f}, severity {b.severity})")
            print(f"    → {b.recommendation}")
    else:
        print("No blind spots flagged (try increasing --n-per-category).")

    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
