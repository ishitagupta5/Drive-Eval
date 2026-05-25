// driveeval/cpp/src/ttc_core.hpp
//
// Pure-C++ time-to-collision computation kernel.
//
// Data layout is column-major / structure-of-arrays so a Python caller
// (typically with NumPy contiguous arrays) can pass buffers directly through
// pybind11 without copying.
//
// The kernel matches the semantics of driveeval/metrics/ttc.py:
//   - Only consider agents ahead of ego (longitudinal > 0.5 m)
//   - Only consider agents within LANE_TOLERANCE_M (default 2.0 m) laterally
//   - Only consider closing agents (closing speed > 0.1 m/s)
//   - Return the minimum TTC across qualifying agents; NaN if none qualify

#pragma once

#include <cstddef>
#include <vector>

namespace driveeval {

constexpr double LANE_TOLERANCE_M = 2.0;
constexpr double MIN_LONGITUDINAL_M = 0.5;
constexpr double MIN_CLOSING_MPS = 0.1;

// Computes TTC for a single frame.
//
// ego_x, ego_y, ego_heading, ego_vx, ego_vy : ego state at this frame
// agent_x, agent_y, agent_vx, agent_vy      : N agent states (contiguous)
// n_agents                                   : number of agents
//
// Returns: minimum TTC across qualifying agents, or NaN if none qualify.
double compute_ttc_frame(
    double ego_x, double ego_y, double ego_heading,
    double ego_vx, double ego_vy,
    const double* agent_x,
    const double* agent_y,
    const double* agent_vx,
    const double* agent_vy,
    std::size_t n_agents,
    double lane_tolerance_m = LANE_TOLERANCE_M);

// Batch version: computes TTC for n_frames frames.
//
// Output `out_ttc` and `out_defined` arrays must have length n_frames.
// `defined` is 1 where TTC is finite, 0 otherwise.
//
// Agent arrays are jagged across frames; offsets[i+1] - offsets[i] is the
// number of agents at frame i, and agent_*[offsets[i] : offsets[i+1]] holds
// their states.
void compute_ttc_batch(
    const double* ego_x, const double* ego_y,
    const double* ego_heading,
    const double* ego_vx, const double* ego_vy,
    std::size_t n_frames,
    const double* agent_x,
    const double* agent_y,
    const double* agent_vx,
    const double* agent_vy,
    const std::size_t* offsets,  // length n_frames + 1
    double* out_ttc,
    int* out_defined,
    double lane_tolerance_m = LANE_TOLERANCE_M);

}  // namespace driveeval
