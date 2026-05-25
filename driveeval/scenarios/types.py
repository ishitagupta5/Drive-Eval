"""Core data types for driving scenarios.

A Scenario captures a single simulated or recorded driving log:
the ego trajectory, surrounding agents, and metadata (category, version, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


class ScenarioCategory(str, Enum):
    """The 12 scenario categories used for evaluation.

    These mirror the taxonomy used in production AV evaluation work: each category
    has distinct geometry, agent interaction patterns, and risk characteristics, so
    metric behavior should be analyzed per-category rather than pooled.
    """

    HIGHWAY_CRUISE = "highway_cruise"
    HIGHWAY_LANE_CHANGE_LOW_CURVATURE = "highway_lc_low_curvature"
    HIGHWAY_LANE_CHANGE_HIGH_CURVATURE = "highway_lc_high_curvature"
    URBAN_INTERSECTION_PROTECTED = "urban_intersection_protected"
    URBAN_INTERSECTION_UNPROTECTED_LEFT = "urban_intersection_unprotected_left"
    URBAN_FOUR_WAY_STOP = "urban_four_way_stop"
    PEDESTRIAN_CROSSING = "pedestrian_crossing"
    CYCLIST_INTERACTION = "cyclist_interaction"
    PARKING_MANEUVER = "parking_maneuver"
    ROUNDABOUT = "roundabout"
    MERGE_YIELD = "merge_yield"
    CONSTRUCTION_ZONE = "construction_zone"

    @classmethod
    def all(cls) -> List["ScenarioCategory"]:
        return list(cls)


@dataclass
class AgentState:
    """State of a non-ego agent at a single timestep."""

    agent_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    agent_type: str = "vehicle"  # vehicle / pedestrian / cyclist


@dataclass
class EgoState:
    """State of the ego vehicle at a single timestep."""

    t: float  # seconds since scenario start
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    ax: float = 0.0  # longitudinal acceleration
    ay: float = 0.0  # lateral acceleration

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


@dataclass
class Scenario:
    """A complete scenario log.

    Attributes:
        scenario_id: globally unique id
        category: ScenarioCategory
        dt: timestep in seconds (e.g. 0.1 for 10 Hz)
        ego_trajectory: list of EgoState, time-ordered
        agents: per-timestep list of AgentState lists (parallel to ego_trajectory)
        lane_centerline: optional reference path (Nx2) used by lateral_deviation
        params: parameters used to generate the scenario (curvature, speed, etc.)
    """

    scenario_id: str
    category: ScenarioCategory
    dt: float
    ego_trajectory: List[EgoState]
    agents: List[List[AgentState]] = field(default_factory=list)
    lane_centerline: Optional[np.ndarray] = None
    params: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.dt * len(self.ego_trajectory)

    @property
    def num_frames(self) -> int:
        return len(self.ego_trajectory)

    def ego_positions(self) -> np.ndarray:
        return np.array([[s.x, s.y] for s in self.ego_trajectory])

    def ego_velocities(self) -> np.ndarray:
        return np.array([[s.vx, s.vy] for s in self.ego_trajectory])

    def ego_speeds(self) -> np.ndarray:
        return np.array([s.speed for s in self.ego_trajectory])
