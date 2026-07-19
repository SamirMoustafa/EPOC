/**
 * pybind11 module for parallel online mini-batch DP-Means C++ solvers.
 *
 * Each solver lives in its own translation unit and registers itself here.
 * Compiled via pybind11 → parallel_online_minibatch_dp_means._solver_cpp
 */

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace parallel_online_minibatch_dp_means {

void bind_online_solver(py::module_ &m);
void bind_epoc_solver(py::module_ &m);
void bind_gemm_epoc_solver(py::module_ &m);
void bind_minibatch_solver(py::module_ &m);
void bind_parallel_dp_solver(py::module_ &m);
void bind_dace_solver(py::module_ &m);
void bind_ddp_nopar_solver(py::module_ &m);
void bind_maotai_dpmeans_solver(py::module_ &m);

} // namespace parallel_online_minibatch_dp_means

PYBIND11_MODULE(_solver_cpp, m) {
  m.doc() = "C++ parallel online mini-batch DP-Means engine";
  parallel_online_minibatch_dp_means::bind_online_solver(m);
  parallel_online_minibatch_dp_means::bind_epoc_solver(m);
  parallel_online_minibatch_dp_means::bind_gemm_epoc_solver(m);
  parallel_online_minibatch_dp_means::bind_minibatch_solver(m);
  parallel_online_minibatch_dp_means::bind_parallel_dp_solver(m);
  parallel_online_minibatch_dp_means::bind_dace_solver(m);
  parallel_online_minibatch_dp_means::bind_ddp_nopar_solver(m);
  parallel_online_minibatch_dp_means::bind_maotai_dpmeans_solver(m);
}
