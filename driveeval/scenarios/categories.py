"""Per-category metadata used by the harness and report builder.

For each category we declare:
    - expected_metrics: metrics that should be defined for nearly every frame
    - applicability_threshold: minimum coverage % below which we flag a blind spot
    - typical_speed: representative speed band (m/s), used by the scenario generator
    - notes: human-readable notes surfaced in reports
"""

from .types import ScenarioCategory


CATEGORY_METADATA = {
    ScenarioCategory.HIGHWAY_CRUISE: {
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.9,
        "typical_speed": 27.0,
        "notes": "Steady-state following; all metrics should be well-defined.",
    },
    ScenarioCategory.HIGHWAY_LANE_CHANGE_LOW_CURVATURE: {
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 27.0,
        "notes": "Lateral deviation reference is ambiguous mid-maneuver.",
    },
    ScenarioCategory.HIGHWAY_LANE_CHANGE_HIGH_CURVATURE: {
        # Intentionally permissive threshold — empirically this category shows the
        # most pathological behavior in the standard metric stack.
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.6,
        "typical_speed": 22.0,
        "notes": "High-curvature lane changes expose blind spots in standard metrics.",
    },
    ScenarioCategory.URBAN_INTERSECTION_PROTECTED: {
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.85,
        "typical_speed": 12.0,
        "notes": "Protected turn; standard following metrics apply.",
    },
    ScenarioCategory.URBAN_INTERSECTION_UNPROTECTED_LEFT: {
        "expected_metrics": ["ttc", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 8.0,
        "notes": "Yielding behavior; lateral deviation less meaningful in turn.",
    },
    ScenarioCategory.URBAN_FOUR_WAY_STOP: {
        "expected_metrics": ["longitudinal_jerk"],
        "applicability_threshold": 0.75,
        "typical_speed": 6.0,
        "notes": "Stop-and-go; TTC undefined when stopped.",
    },
    ScenarioCategory.PEDESTRIAN_CROSSING: {
        "expected_metrics": ["ttc", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 10.0,
        "notes": "TTC computed against pedestrian; needs cross-type collision check.",
    },
    ScenarioCategory.CYCLIST_INTERACTION: {
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 11.0,
        "notes": "Cyclist may be in lane or adjacent; lateral clearance matters.",
    },
    ScenarioCategory.PARKING_MANEUVER: {
        "expected_metrics": ["longitudinal_jerk"],
        "applicability_threshold": 0.5,
        "typical_speed": 2.0,
        "notes": "Low-speed; TTC and lateral_deviation often undefined.",
    },
    ScenarioCategory.ROUNDABOUT: {
        "expected_metrics": ["ttc", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 9.0,
        "notes": "Curved geometry; lateral deviation reference is ambiguous.",
    },
    ScenarioCategory.MERGE_YIELD: {
        "expected_metrics": ["ttc", "lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.75,
        "typical_speed": 20.0,
        "notes": "Lane merge; similar to LC but with explicit yield obligation.",
    },
    ScenarioCategory.CONSTRUCTION_ZONE: {
        "expected_metrics": ["lateral_deviation", "longitudinal_jerk"],
        "applicability_threshold": 0.7,
        "typical_speed": 13.0,
        "notes": "Off-nominal lane geometry; lateral deviation reference is custom.",
    },
}
