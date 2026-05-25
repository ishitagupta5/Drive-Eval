"""Lateral deviation metric.

Lateral deviation measures the signed perpendicular distance from the ego
position to the nearest point on the reference lane centerline.

This metric has well-known interpretability issues during lane-change
maneuvers: the "reference lane" is ambiguous mid-transition between source
and target lanes. Common implementations resolve this by binding the
reference to one or the other, which produces a misleading discontinuity at
the moment of binding.

This implementation makes the ambiguity explicit by marking lateral deviation
as undefined when:
    1. The reference centerline is not provided.
    2. The ego is far from any centerline point (off-route).
"""

from __future__ import annotations

import numpy as np

from ..scenarios.types import Scenario
from .base import Metric, MetricResult, _aggregate_defined


MAX_DEVIATION_M = 1.85  # Beyond ~half a lane width, the reference is ambiguous.

# This is the metric blind spot specific to lane-change scenarios: during the
# transition, the ego crosses MAX_DEVIATION_M and lateral_deviation is left
# undefined — because the "reference lane" itself becomes ambiguous (source
# vs target). Standard implementations that bind to one lane silently produce
# a discontinuity at the moment of binding; we make the ambiguity visible.


def _lateral_deviation_python(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    n = scenario.num_frames
    values = np.full(n, np.nan)
    defined = np.zeros(n, dtype=bool)

    if scenario.lane_centerline is None or scenario.lane_centerline.shape[0] < 2:
        return values, defined

    cl = scenario.lane_centerline
    cl_diffs = np.diff(cl, axis=0)
    cl_lens = np.linalg.norm(cl_diffs, axis=1)
    # Tangent at each segment start
    cl_tangents = cl_diffs / (cl_lens[:, None] + 1e-9)

    for i, ego in enumerate(scenario.ego_trajectory):
        ego_pos = np.array([ego.x, ego.y])
        # Find nearest centerline point
        diffs = cl[:-1] - ego_pos
        # Project ego onto each segment
        s = -(diffs * cl_tangents).sum(axis=1)
        s = np.clip(s, 0.0, cl_lens)
        closest_points = cl[:-1] + s[:, None] * cl_tangents
        dists = np.linalg.norm(closest_points - ego_pos, axis=1)
        idx = int(np.argmin(dists))
        min_dist = float(dists[idx])

        if min_dist > MAX_DEVIATION_M:
            # Off-route: leave undefined.
            continue

        # Signed deviation: positive = left of centerline (in heading direction)
        seg_tangent = cl_tangents[idx]
        perp = np.array([-seg_tangent[1], seg_tangent[0]])
        signed = float((ego_pos - closest_points[idx]) @ perp)
        values[i] = signed
        defined[i] = True

    return values, defined


class LateralDeviation(Metric):
    name = "lateral_deviation"

    def compute(self, scenario: Scenario) -> MetricResult:
        values, defined = _lateral_deviation_python(scenario)
        return MetricResult(
            name=self.name,
            scenario_id=scenario.scenario_id,
            values=values,
            defined=defined,
            aggregate=_aggregate_defined(np.abs(values), defined),
        )
