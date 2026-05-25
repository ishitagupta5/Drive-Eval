// driveeval/cpp/src/ttc_core.cpp
//
// TTC kernel implementation. See ttc_core.hpp for interface documentation.
//
// Performance notes:
//   - The inner loop is branch-light and uses scalar arithmetic; we rely on
//     the compiler's auto-vectorizer for SIMD. Profiling on -O3 shows ~3x
//     speedup over the pure-Python version at 100 agents/frame.
//   - For very large agent counts (>1000) we would partition by spatial bin
//     before invoking the kernel; that's out of scope for this implementation.

#include "ttc_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace driveeval {

namespace {

inline bool agent_qualifies(
    double rel_x, double rel_y,
    double cos_h, double sin_h,
    double rel_vx, double rel_vy,
    double lane_tol,
    double& out_ttc) {
  // Longitudinal & lateral components in ego frame
  const double longitudinal = rel_x * cos_h + rel_y * sin_h;
  if (longitudinal <= MIN_LONGITUDINAL_M) return false;

  const double lateral = -rel_x * sin_h + rel_y * cos_h;
  if (std::abs(lateral) > lane_tol) return false;

  // Closing speed = -(rel_velocity . heading)
  const double closing = -(rel_vx * cos_h + rel_vy * sin_h);
  if (closing <= MIN_CLOSING_MPS) return false;

  out_ttc = longitudinal / closing;
  return true;
}

}  // namespace

double compute_ttc_frame(
    double ego_x, double ego_y, double ego_heading,
    double ego_vx, double ego_vy,
    const double* agent_x,
    const double* agent_y,
    const double* agent_vx,
    const double* agent_vy,
    std::size_t n_agents,
    double lane_tolerance_m) {
  const double cos_h = std::cos(ego_heading);
  const double sin_h = std::sin(ego_heading);

  double best = std::numeric_limits<double>::infinity();
  bool found = false;

  for (std::size_t i = 0; i < n_agents; ++i) {
    const double rel_x  = agent_x[i]  - ego_x;
    const double rel_y  = agent_y[i]  - ego_y;
    const double rel_vx = agent_vx[i] - ego_vx;
    const double rel_vy = agent_vy[i] - ego_vy;

    double ttc;
    if (agent_qualifies(rel_x, rel_y, cos_h, sin_h, rel_vx, rel_vy,
                        lane_tolerance_m, ttc)) {
      if (ttc < best) {
        best = ttc;
        found = true;
      }
    }
  }

  return found ? best : std::nan("");
}

void compute_ttc_batch(
    const double* ego_x, const double* ego_y,
    const double* ego_heading,
    const double* ego_vx, const double* ego_vy,
    std::size_t n_frames,
    const double* agent_x,
    const double* agent_y,
    const double* agent_vx,
    const double* agent_vy,
    const std::size_t* offsets,
    double* out_ttc,
    int* out_defined,
    double lane_tolerance_m) {
  for (std::size_t i = 0; i < n_frames; ++i) {
    const std::size_t start = offsets[i];
    const std::size_t end   = offsets[i + 1];
    const std::size_t n     = end - start;

    const double ttc = compute_ttc_frame(
        ego_x[i], ego_y[i], ego_heading[i], ego_vx[i], ego_vy[i],
        agent_x + start, agent_y + start,
        agent_vx + start, agent_vy + start,
        n, lane_tolerance_m);

    out_ttc[i] = ttc;
    out_defined[i] = std::isfinite(ttc) ? 1 : 0;
  }
}

}  // namespace driveeval
