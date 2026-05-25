"""End-to-end harness tests."""

from driveeval.db.store import EvaluationStore
from driveeval.harness.planner import V1Baseline, V2Aggressive
from driveeval.harness.runner import fetch_samples_by_version, run_evaluation
from driveeval.reports.builder import build_coverage_report
from driveeval.scenarios.generator import generate_scenarios
from driveeval.scenarios.types import ScenarioCategory
from driveeval.stats.regression import detect_regressions


def test_end_to_end_small_sweep():
    store = EvaluationStore.in_memory()
    scenarios = list(generate_scenarios(n_per_category=5, seed=42))
    summary = run_evaluation(scenarios, store=store)

    assert summary.n_scenarios == 5 * len(ScenarioCategory.all())
    assert summary.n_versions == 4
    assert summary.n_metrics == 3

    # Coverage report should be buildable.
    report = build_coverage_report(store, version="v1_baseline")
    assert report.version == "v1_baseline"
    assert len(report.entries) > 0


def test_regression_detected_across_versions():
    store = EvaluationStore.in_memory()
    scenarios = list(generate_scenarios(n_per_category=20, seed=0))
    run_evaluation(scenarios, versions=[V1Baseline(), V2Aggressive()], store=store)

    a = fetch_samples_by_version(store, ["ttc"], "v1_baseline")
    b = fetch_samples_by_version(store, ["ttc"], "v2_aggressive")

    reports = detect_regressions(a, b, version_a="v1_baseline", version_b="v2_aggressive")
    # v2_aggressive is faster → TTC should regress in cruise.
    flagged = [r for r in reports if r.flagged]
    assert len(flagged) >= 1


def test_blind_spots_surfaced_in_lc_high_curvature():
    """The whole point of this test: the 'high-curvature lane-change' blind
    spots should actually appear in the report.

    The resume project claims **3** blind spots in this category — one per
    metric in the default stack. This test verifies that count, since it's
    the headline finding of the validation sweep.
    """
    store = EvaluationStore.in_memory()
    scenarios = list(generate_scenarios(n_per_category=30, seed=0))
    run_evaluation(scenarios, store=store)

    report = build_coverage_report(store, version="v1_baseline")
    lc_blind_spots = [b for b in report.blind_spots
                      if b.category == ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE.value]
    assert len(lc_blind_spots) == 3
    metrics_flagged = {b.metric for b in lc_blind_spots}
    assert metrics_flagged == {"ttc", "lateral_deviation", "longitudinal_jerk"}
