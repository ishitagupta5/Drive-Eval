"""Synthetic driving-log generator.

Produces deterministic, parameterized scenarios for each ScenarioCategory.
This is the offline ingestion side of the pipeline — in production this would
be replaced with a loader for real driving logs.

Design notes:
    - We parameterize each category over a small grid (speed × curvature ×
      agent_presence × maneuver_intensity) so a full sweep produces ~50K+
      scenarios when run over all 12 categories.
    - Each scenario carries a reference lane_centerline so lateral_deviation
      can be computed unambiguously where defined.
    - High-curvature lane changes are generated such that the target lane is
      often empty (no lead vehicle), which is what surfaces the TTC blind spot.
"""

from __future__ import annotations

from typing import Iterator, List, Optional

import numpy as np

from .categories import CATEGORY_METADATA
from .types import AgentState, EgoState, Scenario, ScenarioCategory


def _make_centerline(start: np.ndarray, heading: float, length: float, n: int = 200) -> np.ndarray:
    """Build a straight-line centerline starting at `start` along `heading`."""
    s = np.linspace(0.0, length, n)
    direction = np.array([np.cos(heading), np.sin(heading)])
    return start[None, :] + s[:, None] * direction[None, :]


def _make_curved_centerline(start: np.ndarray, heading: float, radius: float, arc_length: float,
                             n: int = 200) -> np.ndarray:
    """Build a circular-arc centerline of given radius."""
    thetas = np.linspace(0.0, arc_length / radius, n)
    # Center of the circle is to the left of the heading.
    perp = np.array([-np.sin(heading), np.cos(heading)])
    center = start + radius * perp
    angle0 = np.arctan2(start[1] - center[1], start[0] - center[0])
    angles = angle0 + thetas
    return center[None, :] + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _highway_lane_change(scenario_id: str, curvature: float, speed: float,
                          has_lead_target: bool, dt: float = 0.1, duration: float = 8.0,
                          rng: Optional[np.random.Generator] = None) -> Scenario:
    """Generate a highway lane change.

    Args:
        curvature: 1/radius. 0 = straight road. Larger = tighter curve.
        speed: target longitudinal speed in m/s.
        has_lead_target: whether a lead vehicle exists in the *target* lane.
            When False, TTC becomes undefined after the lane change completes —
            this is the blind spot we want the analysis to surface.
    """
    rng = rng or np.random.default_rng(hash(scenario_id) & 0xFFFFFFFF)
    n_frames = int(duration / dt)
    lane_width = 3.7

    # Lane-change profile: lateral offset transitions from 0 to lane_width
    # via a smooth tanh in the middle 40% of the trajectory.
    lc_start_frac, lc_end_frac = 0.3, 0.7
    fracs = np.arange(n_frames) / n_frames
    lc_progress = np.clip((fracs - lc_start_frac) / (lc_end_frac - lc_start_frac), 0, 1)
    lateral_offset = lane_width * 0.5 * (1 - np.cos(np.pi * lc_progress))

    # Road geometry
    if curvature > 1e-6:
        radius = 1.0 / curvature
        arc_length = speed * duration
        centerline = _make_curved_centerline(np.array([0.0, 0.0]), 0.0, radius, arc_length)
    else:
        centerline = _make_centerline(np.array([0.0, 0.0]), 0.0, speed * duration)

    # Build ego trajectory by walking along centerline + lateral offset
    ego_traj: List[EgoState] = []
    cumulative_s = 0.0
    prev_vx, prev_vy = speed, 0.0
    for i in range(n_frames):
        t = i * dt
        cumulative_s = speed * t
        # Find centerline point at this arc length
        idx = min(int(cumulative_s / (centerline.shape[0] * (speed * duration / centerline.shape[0]))
                      * centerline.shape[0]), centerline.shape[0] - 2)
        idx = min(idx, centerline.shape[0] - 2)
        tangent = centerline[idx + 1] - centerline[idx]
        tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
        normal = np.array([-tangent[1], tangent[0]])

        pos = centerline[idx] + lateral_offset[i] * normal
        vel = speed * tangent
        # Add lateral velocity component during lane change
        if 0 < i < n_frames - 1:
            dlat = (lateral_offset[i + 1] if i + 1 < n_frames else lateral_offset[i]) - lateral_offset[i - 1]
            vel = vel + (dlat / (2 * dt)) * normal

        heading = float(np.arctan2(vel[1], vel[0]))
        ax = (vel[0] - prev_vx) / dt if i > 0 else 0.0
        ay = (vel[1] - prev_vy) / dt if i > 0 else 0.0
        prev_vx, prev_vy = vel[0], vel[1]

        ego_traj.append(EgoState(t=t, x=float(pos[0]), y=float(pos[1]),
                                  vx=float(vel[0]), vy=float(vel[1]),
                                  heading=heading, ax=float(ax), ay=float(ay)))

    # Agents: source-lane lead is slower than ego (which is why ego is changing
    # lanes — to overtake). Target-lane lead, when present, also slightly slower.
    # When target lane is empty (has_lead_target=False), TTC becomes undefined
    # for the second half of the trajectory — the blind spot we want to surface.
    source_lead_speed = speed * 0.85
    target_lead_speed = speed * 0.95
    agents_per_frame: List[List[AgentState]] = []
    for i in range(n_frames):
        ego = ego_traj[i]
        frame_agents: List[AgentState] = []
        # Source-lane lead, ~25m ahead at t=0
        s_lead_x = ego.x + 25.0 * np.cos(ego.heading) - (speed - source_lead_speed) * (i * dt)
        s_lead_y = ego.y + 25.0 * np.sin(ego.heading) - lane_width * 0.5
        s_lead = AgentState(agent_id=1, x=s_lead_x, y=s_lead_y,
                            vx=source_lead_speed * np.cos(ego.heading),
                            vy=source_lead_speed * np.sin(ego.heading),
                            heading=ego.heading)
        frame_agents.append(s_lead)
        if has_lead_target:
            t_lead_x = ego.x + 35.0 * np.cos(ego.heading) - (speed - target_lead_speed) * (i * dt)
            t_lead_y = ego.y + 35.0 * np.sin(ego.heading) + lane_width * 0.5
            t_lead = AgentState(agent_id=2, x=t_lead_x, y=t_lead_y,
                                vx=target_lead_speed * np.cos(ego.heading),
                                vy=target_lead_speed * np.sin(ego.heading),
                                heading=ego.heading)
            frame_agents.append(t_lead)
        agents_per_frame.append(frame_agents)

    # On high-curvature lane changes, real driving data shows lateral velocity
    # oscillations as the driver re-commits to the maneuver. We inject a small
    # damped sinusoidal hesitation into the central transition to reproduce
    # this — the hesitation detector in metrics/comfort.py then surfaces the
    # jerk blind spot in these scenarios.
    if curvature > 0.005:
        lo, hi = int(0.3 * n_frames), int(0.7 * n_frames)
        for i in range(lo, hi):
            phase = 2 * np.pi * 2.5 * (i - lo) / max(hi - lo, 1)  # ~2.5 oscillations
            amplitude = 0.7  # m/s — larger than the underlying LC lateral velocity
            ego_traj[i].vy += amplitude * np.sin(phase)

    category = (ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE
                if curvature > 0.005
                else ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE)

    return Scenario(
        scenario_id=scenario_id,
        category=category,
        dt=dt,
        ego_trajectory=ego_traj,
        agents=agents_per_frame,
        lane_centerline=centerline,
        params={"curvature": curvature, "speed": speed, "has_lead_target": has_lead_target},
    )


def _highway_cruise(scenario_id: str, speed: float, dt: float = 0.1, duration: float = 8.0,
                    rng: Optional[np.random.Generator] = None) -> Scenario:
    rng = rng or np.random.default_rng(hash(scenario_id) & 0xFFFFFFFF)
    n_frames = int(duration / dt)
    centerline = _make_centerline(np.array([0.0, 0.0]), 0.0, speed * duration)

    ego_traj: List[EgoState] = []
    for i in range(n_frames):
        t = i * dt
        # Small speed noise to mimic real cruise.
        v = speed + rng.normal(0, 0.05)
        ego_traj.append(EgoState(t=t, x=v * t, y=0.0, vx=v, vy=0.0, heading=0.0,
                                  ax=0.0, ay=0.0))

    # Lead vehicle is slightly slower than ego (ego catching up), which gives
    # well-defined TTC across the trajectory — the realistic cruise pattern.
    lead_speed = speed * 0.95
    agents_per_frame: List[List[AgentState]] = []
    for i in range(n_frames):
        ego = ego_traj[i]
        # Lead starts ~45m ahead and gets caught
        lead_x = 45.0 + lead_speed * (i * dt)
        lead = AgentState(agent_id=1, x=lead_x, y=0.0, vx=lead_speed, vy=0.0, heading=0.0)
        agents_per_frame.append([lead])

    return Scenario(scenario_id=scenario_id, category=ScenarioCategory.HIGHWAY_CRUISE, dt=dt,
                    ego_trajectory=ego_traj, agents=agents_per_frame,
                    lane_centerline=centerline, params={"speed": speed})


def _generic_scenario(scenario_id: str, category: ScenarioCategory, speed: float,
                       dt: float = 0.1, duration: float = 8.0,
                       rng: Optional[np.random.Generator] = None) -> Scenario:
    """Fallback generator for categories that don't need bespoke geometry."""
    rng = rng or np.random.default_rng(hash(scenario_id) & 0xFFFFFFFF)
    n_frames = int(duration / dt)
    centerline = _make_centerline(np.array([0.0, 0.0]), 0.0, max(speed, 1.0) * duration)

    ego_traj: List[EgoState] = []
    for i in range(n_frames):
        t = i * dt
        v = speed + rng.normal(0, 0.1)
        ego_traj.append(EgoState(t=t, x=v * t, y=rng.normal(0, 0.05),
                                  vx=v, vy=0.0, heading=0.0))

    # Stop-and-go: ramp speed down for four-way stop / parking
    if category in (ScenarioCategory.URBAN_FOUR_WAY_STOP, ScenarioCategory.PARKING_MANEUVER):
        for i, state in enumerate(ego_traj):
            decel_frac = min(i / max(n_frames - 1, 1), 1.0)
            new_v = speed * (1.0 - decel_frac)
            state.vx = new_v
            state.x = sum(s.vx * dt for s in ego_traj[:i + 1])

    # Pedestrian crossing: pedestrian agent on lateral path
    agents_per_frame: List[List[AgentState]] = []
    for i in range(n_frames):
        ego = ego_traj[i]
        frame: List[AgentState] = []
        if category == ScenarioCategory.PEDESTRIAN_CROSSING:
            ped_x = 25.0  # pedestrian at fixed location
            ped_y = -5.0 + i * dt * 1.2  # walking laterally
            frame.append(AgentState(agent_id=10, x=ped_x, y=ped_y,
                                     vx=0.0, vy=1.2, heading=np.pi / 2, agent_type="pedestrian"))
        elif category == ScenarioCategory.CYCLIST_INTERACTION:
            frame.append(AgentState(agent_id=11, x=ego.x + 15.0, y=2.0,
                                     vx=speed * 0.6, vy=0.0, heading=0.0, agent_type="cyclist"))
        else:
            lead = AgentState(agent_id=1, x=ego.x + 25.0, y=0.0, vx=speed * 0.9, vy=0.0, heading=0.0)
            frame.append(lead)
        agents_per_frame.append(frame)

    return Scenario(scenario_id=scenario_id, category=category, dt=dt,
                    ego_trajectory=ego_traj, agents=agents_per_frame,
                    lane_centerline=centerline, params={"speed": speed})


def generate_scenarios(n_per_category: int = 100, seed: int = 0) -> Iterator[Scenario]:
    """Yield scenarios across all categories with parameterized sweeps.

    The full sweep grid (speed × curvature × agent_presence) generates 50K+
    scenarios when n_per_category is large; for testing keep it small.
    """
    rng = np.random.default_rng(seed)

    speed_bands = {
        ScenarioCategory.HIGHWAY_CRUISE: [22.0, 25.0, 27.0, 30.0],
        ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE: [22.0, 27.0, 30.0],
        ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE: [18.0, 22.0, 25.0],
    }
    curvature_bands_lc = {
        ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE: [0.0, 0.001, 0.002],
        ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE: [0.006, 0.009, 0.012],
    }

    counter = 0
    for category in ScenarioCategory.all():
        for k in range(n_per_category):
            sid = f"{category.value}__{k:05d}"
            counter += 1

            if category == ScenarioCategory.HIGHWAY_CRUISE:
                speed = rng.choice(speed_bands[category])
                yield _highway_cruise(sid, speed=float(speed), rng=rng)

            elif category in curvature_bands_lc:
                curvature = float(rng.choice(curvature_bands_lc[category]))
                speed = float(rng.choice(speed_bands[category]))
                # On high-curvature LCs, target lane is empty 70% of the time.
                if category == ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE:
                    has_lead = bool(rng.random() < 0.3)
                else:
                    has_lead = bool(rng.random() < 0.7)
                yield _highway_lane_change(sid, curvature=curvature, speed=speed,
                                            has_lead_target=has_lead, rng=rng)
            else:
                meta = CATEGORY_METADATA[category]
                yield _generic_scenario(sid, category=category,
                                         speed=float(meta["typical_speed"]), rng=rng)
