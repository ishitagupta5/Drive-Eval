"""Tests for behavioral metrics."""

import numpy as np
import pytest

from driveeval.metrics import LateralDeviation, LongitudinalJerk, TimeToCollision
from driveeval.scenarios.generator import (
    _highway_cruise,
    _highway_lane_change,
)


def test_ttc_defined_for_cruise():
    """In cruise with lead slightly slower than ego, ego is closing → TTC is defined
    across most of the trajectory."""
    s = _highway_cruise("cruise_test", speed=25.0)
    ttc = TimeToCollision().compute(s)
    # Ego is closing on a slower lead → TTC should be well-defined.
    assert ttc.coverage > 0.8
    # And finite where defined
    import numpy as np
    assert np.isfinite(ttc.values[ttc.defined]).all()


def test_ttc_undefined_when_target_lane_empty():
    """High-curvature LC with no lead in target lane should leave TTC undefined
    for the second half of the trajectory after the lane change completes."""
    s = _highway_lane_change("lc_test", curvature=0.01, speed=22.0,
                              has_lead_target=False)
    ttc = TimeToCollision().compute(s)
    # Coverage should be substantially below 1.0 — this is the blind spot.
    assert ttc.coverage < 0.5


def test_lateral_deviation_finite_on_cruise():
    s = _highway_cruise("cruise_lat", speed=25.0)
    ld = LateralDeviation().compute(s)
    assert ld.coverage > 0.9
    # Mean signed deviation near zero
    assert abs(np.nanmean(ld.values)) < 0.5


def test_longitudinal_jerk_boundary_undefined():
    """First and last frames of jerk should be undefined (boundary)."""
    s = _highway_cruise("jerk_test", speed=25.0)
    j = LongitudinalJerk().compute(s)
    assert not j.defined[0]
    assert not j.defined[-1]
    # Interior should be defined.
    assert j.defined[1:-1].all()


def test_metric_result_empty():
    from driveeval.metrics.base import MetricResult
    r = MetricResult.empty("ttc", "test_sid", 10)
    assert r.coverage == 0.0
    assert r.num_defined == 0
    assert np.isnan(r.aggregate)
