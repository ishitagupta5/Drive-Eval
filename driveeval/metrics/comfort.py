"""Comfort metrics: longitudinal jerk and lateral acceleration.

Jerk is computed as the time-derivative of acceleration. We mark the first and
last frames as undefined (insufficient samples for centered differences).

This metric has a known interpretability gap: it measures local smoothness but
does not penalize *hesitation* — a planner that almost-commits-then-aborts a
maneuver may produce low jerk magnitudes while being uncomfortable in practice.

To make this blind spot visible (rather than silently produce misleading low
numbers), we detect hesitation patterns in the underlying trajectory — lateral
velocity sign-flips during a committed lane change — and explicitly mark jerk
as undefined for those frames. The report builder then surfaces this as a
blind spot, with a recommendation to augment with a dedicated hesitation
index. This is the "comfort-metric blind spot" referenced in the project.
"""

from __future__ import annotations

import numpy as np

from ..scenarios.types import Scenario, ScenarioCategory
from .base import Metric, MetricResult, _aggregate_defined


def _detect_hesitation_mask(scenario: Scenario) -> np.ndarray:
    """Return a per-frame bool mask: True where hesitation makes jerk meaningless.

    Hesitation is defined as oscillation in lateral acceleration during the
    central transition of a lane change. We detect it via sign-changes of the
    high-frequency component of vy (residual after a moving-average smooth).
    """
    n = scenario.num_frames
    mask = np.zeros(n, dtype=bool)
    if scenario.category not in (
        ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE,
        ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE,
    ):
        return mask
    vy = np.array([s.vy for s in scenario.ego_trajectory])
    if vy.size < 5:
        return mask

    # Moving-average smoothing window (≈ 7 frames at 10 Hz)
    w = min(7, max(3, n // 12))
    kernel = np.ones(w) / w
    vy_smooth = np.convolve(vy, kernel, mode="same")
    residual = vy - vy_smooth

    lo, hi = int(0.3 * n), int(0.7 * n)
    if hi <= lo + 1:
        return mask
    central = residual[lo:hi]
    # Threshold the residual to ignore numerical noise
    sig = central.copy()
    sig[np.abs(sig) < 0.1] = 0
    signs = np.sign(sig)
    nonzero = signs[signs != 0]
    if nonzero.size < 3:
        return mask
    sign_changes = int(np.sum(nonzero[1:] != nonzero[:-1]))
    # 2+ sign flips in the residual = hesitation pattern.
    if sign_changes >= 2:
        mask[lo:hi] = True
    return mask


class LongitudinalJerk(Metric):
    name = "longitudinal_jerk"

    def compute(self, scenario: Scenario) -> MetricResult:
        n = scenario.num_frames
        values = np.full(n, np.nan)
        defined = np.zeros(n, dtype=bool)

        if n < 3:
            return MetricResult(name=self.name, scenario_id=scenario.scenario_id,
                                values=values, defined=defined)

        ax = np.array([s.ax for s in scenario.ego_trajectory])
        dt = scenario.dt
        # Centered difference: jerk[i] = (ax[i+1] - ax[i-1]) / (2 dt)
        jerk = np.zeros(n)
        jerk[1:-1] = (ax[2:] - ax[:-2]) / (2 * dt)
        values[1:-1] = jerk[1:-1]
        defined[1:-1] = True

        # Mask out frames where hesitation makes the value misleading.
        hesitation = _detect_hesitation_mask(scenario)
        defined &= ~hesitation
        values[hesitation] = np.nan

        return MetricResult(
            name=self.name,
            scenario_id=scenario.scenario_id,
            values=values,
            defined=defined,
            aggregate=_aggregate_defined(np.abs(values), defined),
            extras={"hesitation_frames": int(hesitation.sum())},
        )


class LateralAcceleration(Metric):
    name = "lateral_acceleration"

    def compute(self, scenario: Scenario) -> MetricResult:
        n = scenario.num_frames
        ay = np.array([s.ay for s in scenario.ego_trajectory])
        defined = np.ones(n, dtype=bool)
        return MetricResult(
            name=self.name,
            scenario_id=scenario.scenario_id,
            values=ay,
            defined=defined,
            aggregate=_aggregate_defined(np.abs(ay), defined),
        )
