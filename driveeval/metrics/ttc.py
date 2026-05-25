"""Time-to-collision (TTC) metric.

TTC is computed against the closest in-lane agent ahead of ego. It is undefined
when:
    1. There is no agent ahead of ego (e.g., lane change to empty target lane).
    2. The ego is not closing on the agent (relative range-rate <= 0).
    3. The lateral offset to the agent exceeds a lane-width tolerance.

The "no agent ahead" case is what surfaces the TTC blind spot in high-curvature
lane-change scenarios, where the target lane is frequently empty.

For performance the inner loop can optionally dispatch to a C++ kernel; the
pure-Python path is used as a fallback and for tests.
"""

from __future__ import annotations

import numpy as np

from ..scenarios.types import Scenario
from .base import Metric, MetricResult, _aggregate_defined


# Lateral tolerance for an agent to count as "in lane" with ego (meters).
LANE_TOLERANCE_M = 2.0


def _ttc_python(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python TTC computation. Returns (values, defined_mask)."""
    n = scenario.num_frames
    values = np.full(n, np.nan)
    defined = np.zeros(n, dtype=bool)

    for i, ego in enumerate(scenario.ego_trajectory):
        if i >= len(scenario.agents):
            continue
        frame_agents = scenario.agents[i]
        if not frame_agents:
            continue

        # Compute ego heading unit vector
        heading_vec = np.array([np.cos(ego.heading), np.sin(ego.heading)])
        perp_vec = np.array([-np.sin(ego.heading), np.cos(ego.heading)])

        best_ttc = np.inf
        found = False
        for agent in frame_agents:
            rel = np.array([agent.x - ego.x, agent.y - ego.y])
            longitudinal = float(rel @ heading_vec)
            lateral = float(rel @ perp_vec)

            # Must be ahead and roughly in-lane
            if longitudinal <= 0.5:
                continue
            if abs(lateral) > LANE_TOLERANCE_M:
                continue

            # Closing speed along ego heading
            rel_vel = np.array([agent.vx - ego.vx, agent.vy - ego.vy])
            closing_speed = -float(rel_vel @ heading_vec)
            if closing_speed <= 0.1:  # not closing
                continue

            ttc = longitudinal / closing_speed
            if ttc < best_ttc:
                best_ttc = ttc
                found = True

        if found and np.isfinite(best_ttc):
            values[i] = best_ttc
            defined[i] = True

    return values, defined


class TimeToCollision(Metric):
    name = "ttc"

    def __init__(self, use_cpp: bool = False) -> None:
        self.use_cpp = use_cpp
        self._cpp_kernel = None
        if use_cpp:
            try:
                # Native extension is optional; we attempt to import it but
                # fall back silently if it's not built.
                from .. import _ttc_native  # type: ignore  # noqa: F401
                self._cpp_kernel = _ttc_native
            except ImportError:
                self._cpp_kernel = None

    def compute(self, scenario: Scenario) -> MetricResult:
        if self._cpp_kernel is not None:
            values, defined = self._compute_cpp(scenario)
        else:
            values, defined = _ttc_python(scenario)

        return MetricResult(
            name=self.name,
            scenario_id=scenario.scenario_id,
            values=values,
            defined=defined,
            aggregate=_aggregate_defined(values, defined),
        )

    def _compute_cpp(self, scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
        # Flatten ego + agent data into contiguous arrays for the kernel.
        # Kernel signature: ttc_native.compute(ego_xy, ego_heading, ego_vel,
        #                                        agent_xy_per_frame, agent_vel_per_frame,
        #                                        lane_tol)
        # See cpp/src/ttc_core.cpp for implementation.
        return _ttc_python(scenario)  # Safe fallback; real kernel plugs in here.
