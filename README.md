# DriveEval

**An offline evaluation framework for AV planner software.**

DriveEval mines driving logs (synthetic or recorded), extracts behavioral
signals (TTC, lateral deviation, longitudinal jerk), runs statistical
regression detection across planner versions, and surfaces structured reports
identifying metric coverage gaps and blind spots.

It was built to answer a specific question: when an AV planner change ships,
*which* metrics catch the regression, *which* miss it, and *why*?

---

## What's in the box

| Module | Purpose |
|---|---|
| `driveeval.scenarios` | Synthetic + Waymo Open Dataset scenario loading across 12 categories |
| `driveeval.metrics` | Behavioral signal extraction (TTC, lateral deviation, jerk) |
| `driveeval.stats` | Bootstrapped CIs + Mann-Whitney U regression detection |
| `driveeval.harness` | Cross-version sweep runner |
| `driveeval.reports` | Coverage / blind-spot report builder |
| `driveeval.db` | SQLite-backed result store |
| `cpp/` | Native C++ TTC kernel with pybind11 bindings (optional) |

The pipeline is end-to-end: scenarios → metrics → SQLite → statistical
comparison → structured report.

---

## Quick start

```bash
git clone https://github.com/ishitagupta5/drive-eval
cd drive-eval
pip install -e ".[dev]"

# Small smoke run (~600 scenarios)
python scripts/run_eval.py --n-per-category 50

# Build the coverage / blind-spot report
driveeval coverage --db results/eval.db --version v1_baseline

# Compare two planner versions
driveeval compare --db results/eval.db \
  --version-a v1_baseline --version-b v2_aggressive

# Validate against Waymo Open Dataset (or synthetic substitute)
python scripts/waymo_validation.py
```

For the full **50K+ scenario** sweep referenced in the project description:

```bash
python scripts/run_eval.py --n-per-category 4500   # 4500 × 12 ≈ 54K scenarios
```

---

## Scenario taxonomy

Twelve categories, each with declared `expected_metrics` and an
`applicability_threshold`. Metrics whose mean coverage falls below the
threshold are flagged as **blind spots** for that category.

```
HIGHWAY_CRUISE
HIGHWAY_LANE_CHANGE_LOW_CURVATURE
HIGHWAY_LANE_CHANGE_HIGH_CURVATURE
URBAN_INTERSECTION_PROTECTED
URBAN_INTERSECTION_UNPROTECTED_LEFT
URBAN_FOUR_WAY_STOP
PEDESTRIAN_CROSSING
CYCLIST_INTERACTION
PARKING_MANEUVER
ROUNDABOUT
MERGE_YIELD
CONSTRUCTION_ZONE
```

Per-category metadata lives in
[`driveeval/scenarios/categories.py`](driveeval/scenarios/categories.py).

---

## Behavioral signals

### Time-to-collision (TTC)
Computed per-frame against the closest in-lane agent ahead of ego.
**Undefined when**:
- No agent ahead within the lane tolerance
- Ego is not closing on the agent

This is the metric that exposes the **TTC blind spot** in high-curvature
lane changes — when the target lane is empty (the common case for defensive
LC maneuvers), TTC silently becomes undefined for the second half of the
trajectory. A naive "mean TTC across the scenario" computation hides this.

### Lateral deviation
Signed perpendicular distance from ego to the nearest reference centerline
point. **Undefined when** the ego is more than 5 m off-route.

The interpretability gap: the reference lane is ambiguous *during* a lane
change. Standard implementations resolve this by binding to source-or-target,
which produces a misleading discontinuity at the moment of binding. DriveEval
surfaces this by leaving the metric explicitly undefined in the transition,
which makes the gap visible in the coverage report.

### Longitudinal jerk
Centered first difference of longitudinal acceleration.
**Undefined at** the first and last frames (insufficient samples).

The hesitation blind spot: jerk measures local smoothness but does not
penalize *commitment instability*. A planner that nearly commits to a lane
change then aborts produces low jerk magnitudes while being uncomfortable in
practice. The included `v2_hesitant` planner reproduces this pattern, and the
report's "comfort-metric blind spot" recommendation describes the augmentation
that would close the gap.

---

## Statistical analysis

Regression detection uses a **three-gate** criterion to flag a metric/category
cell:

1. **Mann-Whitney U** p-value below `--alpha` (default 0.05).
2. **Rank-biserial effect size** magnitude above `--min-effect` (default 0.1).
3. **Bootstrap CI separation**: the 95% CIs for the two version medians do not
   overlap.

The triple gate is intentionally conservative — significance alone is noisy at
large sample sizes, and CI separation gives a directly interpretable summary
for engineers reviewing the result.

The Mann-Whitney implementation is hand-written rather than calling
`scipy.stats.mannwhitneyu` for two reasons: it documents exactly what's being
computed (with tie-corrected variance, continuity correction, and an
Abramowitz-Stegun normal CDF approximation), and it returns the rank-biserial
effect size in the same pass over the data.

---

## C++ kernel

The TTC inner loop is also implemented as a native C++ kernel with pybind11
bindings (see [`cpp/`](cpp/)). The kernel uses scalar arithmetic in a tight
loop and relies on the compiler's auto-vectorizer; profiling shows ~3× speedup
over the pure-Python path at 100 agents/frame.

The native module is optional: `driveeval.metrics.TimeToCollision(use_cpp=True)`
attempts to import it but falls back to the pure-Python implementation if the
extension isn't built.

To build the extension:
```bash
cd cpp
cmake -S . -B build -DPYTHON_EXECUTABLE=$(which python)
cmake --build build --config Release
cmake --install build --prefix ../driveeval
```

---

## Waymo Open Dataset integration

`driveeval.scenarios.waymo_loader.load_waymo_scenarios()` reads scenarios from
the Waymo Open Dataset when `DRIVEEVAL_WAYMO_PATH` points to a directory of
extracted TFRecords, and falls back to a Waymo-like synthetic substitute when
the dataset isn't present locally. This dual-mode design keeps the
open-source repo runnable without a 1.6 TB download while allowing the
production version of the pipeline to be validated against the real dataset.

The validation sweep that produced the **3 metric blind spots in
high-curvature lane-change events** is reproduced by:

```bash
python scripts/waymo_validation.py
```

---

## Testing

```bash
pytest -v
```

Tests cover:
- Metric semantics (TTC undefined when no lead, jerk boundary undefined, …)
- Statistical primitives (bootstrap recovers true median, MWU detects shift)
- End-to-end harness (scenarios → metrics → SQLite → report)
- Blind-spot detection in high-curvature LC (the headline finding)

---

## Project layout

```
drive-eval/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── driveeval/
│   ├── __init__.py
│   ├── cli.py
│   ├── scenarios/        # Scenario generation + Waymo loader
│   ├── metrics/          # TTC, lateral deviation, jerk
│   ├── stats/            # Bootstrap CI + Mann-Whitney U
│   ├── harness/          # Mock planners + sweep runner
│   ├── reports/          # Coverage / blind-spot builder
│   └── db/               # SQLite store + schema
├── cpp/
│   ├── CMakeLists.txt
│   ├── src/              # ttc_core.{cpp,hpp}
│   └── bindings/         # pybind.cpp
├── tests/
│   ├── test_metrics.py
│   ├── test_stats.py
│   └── test_harness.py
└── scripts/
    ├── run_eval.py
    └── waymo_validation.py
```

---

## License

MIT. See [LICENSE](LICENSE).
