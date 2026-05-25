// driveeval/cpp/bindings/pybind.cpp
//
// pybind11 bindings for the TTC kernel.
//
// Exposed module: driveeval._ttc_native
//
// Functions:
//   compute_ttc_frame(ego_state, agent_states) -> float
//   compute_ttc_batch(ego_states, agent_states_flat, offsets) -> (ttc, defined)
//
// All array arguments are NumPy arrays of dtype float64 (int64 for offsets).

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "../src/ttc_core.hpp"

namespace py = pybind11;
using driveeval::compute_ttc_batch;
using driveeval::compute_ttc_frame;

namespace {

double py_compute_ttc_frame(
    double ego_x, double ego_y, double ego_heading,
    double ego_vx, double ego_vy,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_x,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_y,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_vx,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_vy,
    double lane_tolerance_m) {
  if (agent_x.size() != agent_y.size() ||
      agent_x.size() != agent_vx.size() ||
      agent_x.size() != agent_vy.size()) {
    throw std::invalid_argument("Agent arrays must have equal length.");
  }
  return compute_ttc_frame(ego_x, ego_y, ego_heading, ego_vx, ego_vy,
                            agent_x.data(), agent_y.data(),
                            agent_vx.data(), agent_vy.data(),
                            static_cast<std::size_t>(agent_x.size()),
                            lane_tolerance_m);
}

py::tuple py_compute_ttc_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> ego_x,
    py::array_t<double, py::array::c_style | py::array::forcecast> ego_y,
    py::array_t<double, py::array::c_style | py::array::forcecast> ego_heading,
    py::array_t<double, py::array::c_style | py::array::forcecast> ego_vx,
    py::array_t<double, py::array::c_style | py::array::forcecast> ego_vy,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_x,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_y,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_vx,
    py::array_t<double, py::array::c_style | py::array::forcecast> agent_vy,
    py::array_t<std::size_t, py::array::c_style | py::array::forcecast> offsets,
    double lane_tolerance_m) {
  const std::size_t n_frames = static_cast<std::size_t>(ego_x.size());
  if (ego_y.size() != static_cast<py::ssize_t>(n_frames) ||
      ego_heading.size() != static_cast<py::ssize_t>(n_frames) ||
      ego_vx.size() != static_cast<py::ssize_t>(n_frames) ||
      ego_vy.size() != static_cast<py::ssize_t>(n_frames)) {
    throw std::invalid_argument("Ego arrays must have equal length n_frames.");
  }
  if (offsets.size() != static_cast<py::ssize_t>(n_frames + 1)) {
    throw std::invalid_argument("offsets must have length n_frames + 1.");
  }

  py::array_t<double> out_ttc(n_frames);
  py::array_t<int> out_defined(n_frames);

  compute_ttc_batch(
      ego_x.data(), ego_y.data(), ego_heading.data(),
      ego_vx.data(), ego_vy.data(),
      n_frames,
      agent_x.data(), agent_y.data(),
      agent_vx.data(), agent_vy.data(),
      offsets.data(),
      out_ttc.mutable_data(), out_defined.mutable_data(),
      lane_tolerance_m);

  return py::make_tuple(out_ttc, out_defined);
}

}  // namespace

PYBIND11_MODULE(_ttc_native, m) {
  m.doc() = "Native C++ TTC kernel for DriveEval.";

  m.def("compute_ttc_frame", &py_compute_ttc_frame,
        py::arg("ego_x"), py::arg("ego_y"), py::arg("ego_heading"),
        py::arg("ego_vx"), py::arg("ego_vy"),
        py::arg("agent_x"), py::arg("agent_y"),
        py::arg("agent_vx"), py::arg("agent_vy"),
        py::arg("lane_tolerance_m") = driveeval::LANE_TOLERANCE_M,
        "Compute TTC at a single frame. Returns NaN if no agent qualifies.");

  m.def("compute_ttc_batch", &py_compute_ttc_batch,
        py::arg("ego_x"), py::arg("ego_y"), py::arg("ego_heading"),
        py::arg("ego_vx"), py::arg("ego_vy"),
        py::arg("agent_x"), py::arg("agent_y"),
        py::arg("agent_vx"), py::arg("agent_vy"),
        py::arg("offsets"),
        py::arg("lane_tolerance_m") = driveeval::LANE_TOLERANCE_M,
        "Batch TTC computation across frames; returns (ttc, defined).");
}
