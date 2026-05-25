"""Mock planner with version-controlled behavior.

A Planner consumes a Scenario and returns a (possibly modified) Scenario
reflecting that planner's commanded behavior. In real evaluation this would
wrap the onboard planner module; here we apply small, deterministic
perturbations to the input trajectory to simulate version drift.

Version semantics:
    - "v1" (baseline): returns the scenario unchanged.
    - "v2_smooth": reduces longitudinal jerk by 30% (a comfort improvement).
    - "v2_aggressive": increases mean closing speed by 8% (a regression in TTC).
    - "v2_hesitant": injects micro-aborts in lateral motion during lane changes
       (the kind of behavior that does NOT show up in jerk metrics, used to
        demonstrate the comfort-metric blind spot).

These are intentionally simple. They exist to give the regression detector
something to find and the report builder a chance to surface blind spots.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..scenarios.types import EgoState, Scenario, ScenarioCategory


@dataclass
class PlannerVersion:
    name: str

    def apply(self, scenario: Scenario) -> Scenario:
        raise NotImplementedError


class V1Baseline(PlannerVersion):
    def __init__(self) -> None:
        super().__init__(name="v1_baseline")

    def apply(self, scenario: Scenario) -> Scenario:
        return scenario


class V2Smooth(PlannerVersion):
    def __init__(self) -> None:
        super().__init__(name="v2_smooth")

    def apply(self, scenario: Scenario) -> Scenario:
        new = copy.deepcopy(scenario)
        for state in new.ego_trajectory:
            state.ax *= 0.7
            state.ay *= 0.7
        return new


class V2Aggressive(PlannerVersion):
    def __init__(self) -> None:
        super().__init__(name="v2_aggressive")

    def apply(self, scenario: Scenario) -> Scenario:
        new = copy.deepcopy(scenario)
        for state in new.ego_trajectory:
            # 8% speed-up — closes on lead vehicles faster, lower TTC.
            state.vx *= 1.08
            state.vy *= 1.08
        return new


class V2Hesitant(PlannerVersion):
    """Adds hesitation noise on lateral motion in LC scenarios.

    Designed to expose the comfort-metric blind spot: the resulting trajectory
    feels uncomfortable to a passenger but produces only modest jerk values
    because the perturbations are small relative to the timestep.
    """

    def __init__(self, hesitation_amplitude_m: float = 0.15) -> None:
        super().__init__(name="v2_hesitant")
        self.amp = hesitation_amplitude_m

    def apply(self, scenario: Scenario) -> Scenario:
        if scenario.category not in (
            ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE,
            ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE,
        ):
            return scenario

        new = copy.deepcopy(scenario)
        rng = np.random.default_rng(hash(scenario.scenario_id) & 0xFFFFFFFF)
        n = len(new.ego_trajectory)

        # Hesitation: small lateral oscillation in middle 40% of trajectory.
        for i in range(n):
            frac = i / max(n - 1, 1)
            if 0.3 < frac < 0.7:
                noise = float(rng.normal(0, self.amp))
                new.ego_trajectory[i].y += noise
                # Smooth velocity update
                if i > 0:
                    dy = new.ego_trajectory[i].y - new.ego_trajectory[i - 1].y
                    new.ego_trajectory[i].vy = dy / new.dt
        return new


def all_versions() -> list[PlannerVersion]:
    return [V1Baseline(), V2Smooth(), V2Aggressive(), V2Hesitant()]
