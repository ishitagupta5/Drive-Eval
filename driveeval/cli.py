"""Command-line interface for DriveEval.

Subcommands:
    run-eval        Generate scenarios, run sweep, persist to SQLite.
    coverage        Build the coverage / blind-spot report.
    compare         Run regression detection between two planner versions.
    waymo-validate  Run validation sweep against the Waymo Open Dataset
                    (synthetic substitute when the dataset is not present).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .db.store import EvaluationStore, open_or_create
from .harness.planner import all_versions
from .harness.runner import fetch_samples_by_version, run_evaluation
from .reports.builder import build_coverage_report
from .scenarios.generator import generate_scenarios
from .scenarios.waymo_loader import load_waymo_scenarios
from .stats.regression import detect_regressions


def _cmd_run_eval(args: argparse.Namespace) -> int:
    store = open_or_create(args.db)
    scenarios = generate_scenarios(n_per_category=args.n_per_category, seed=args.seed)
    summary = run_evaluation(scenarios, store=store)
    print(summary)
    store.close()
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    store = EvaluationStore.open(args.db)
    report = build_coverage_report(store, version=args.version)
    print(report.to_text())
    if args.json:
        Path(args.json).write_text(report.to_json())
        print(f"\nWrote JSON to {args.json}", file=sys.stderr)
    store.close()
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    store = EvaluationStore.open(args.db)
    metric_names = args.metrics.split(",") if args.metrics else None

    a = fetch_samples_by_version(store, metric_names or [], args.version_a)
    b = fetch_samples_by_version(store, metric_names or [], args.version_b)

    reports = detect_regressions(a, b, version_a=args.version_a, version_b=args.version_b,
                                  alpha=args.alpha, min_effect=args.min_effect)

    print(f"Regression detection: {args.version_a} → {args.version_b}")
    print("=" * 70)
    for r in reports:
        print(r.summary())

    flagged = [r for r in reports if r.flagged]
    print()
    print(f"Flagged {len(flagged)} of {len(reports)} (metric, category) cells.")
    store.close()
    return 0 if not flagged else 1


def _cmd_waymo_validate(args: argparse.Namespace) -> int:
    store = open_or_create(args.db)
    scenarios = load_waymo_scenarios(n_per_category=args.n_per_category)
    summary = run_evaluation(scenarios, versions=all_versions(), store=store)
    print(summary)
    print()
    report = build_coverage_report(store, version="v1_baseline")
    print(report.to_text())
    store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    parser = argparse.ArgumentParser(prog="driveeval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-eval", help="Generate scenarios and run metric sweep")
    p_run.add_argument("--db", default="results/eval.db")
    p_run.add_argument("--n-per-category", type=int, default=50)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.set_defaults(func=_cmd_run_eval)

    p_cov = sub.add_parser("coverage", help="Build coverage / blind-spot report")
    p_cov.add_argument("--db", default="results/eval.db")
    p_cov.add_argument("--version", default="v1_baseline")
    p_cov.add_argument("--json", default=None, help="Optional JSON output path")
    p_cov.set_defaults(func=_cmd_coverage)

    p_cmp = sub.add_parser("compare", help="Regression detection between two versions")
    p_cmp.add_argument("--db", default="results/eval.db")
    p_cmp.add_argument("--version-a", default="v1_baseline")
    p_cmp.add_argument("--version-b", default="v2_aggressive")
    p_cmp.add_argument("--metrics", default="ttc,lateral_deviation,longitudinal_jerk")
    p_cmp.add_argument("--alpha", type=float, default=0.05)
    p_cmp.add_argument("--min-effect", type=float, default=0.1)
    p_cmp.set_defaults(func=_cmd_compare)

    p_wmo = sub.add_parser("waymo-validate",
                            help="Validate evaluation pipeline against Waymo Open Dataset")
    p_wmo.add_argument("--db", default="results/waymo_validation.db")
    p_wmo.add_argument("--n-per-category", type=int, default=30)
    p_wmo.set_defaults(func=_cmd_waymo_validate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
