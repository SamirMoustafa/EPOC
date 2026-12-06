/**
 * pybind11 module for the EPOC C++ solvers.
 *
 * Each solver lives in its own translation unit and registers itself here:
 *   - online_solver.cpp     sequential Online reference
 *   - epoc_solver.cpp       EPOC (replay-exact), also the NoRepair ablation
 *   - gemm_epoc_solver.cpp  GEMM-EPOC
 * Compiled via pybind11 -> parallel_online_minibatch_dp_means._solver_cpp
 */

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace parallel_online_minibatch_dp_means {

void bind_online_solver(py::module_ &m);
void bind_epoc_solver(py::module_ &m);
void bind_gemm_epoc_solver(py::module_ &m);

} // namespace parallel_online_minibatch_dp_means

PYBIND11_MODULE(_solver_cpp, m) {
  m.doc() = "C++ engines for EPOC: Exact Parallel Online Clustering";
  parallel_online_minibatch_dp_means::bind_online_solver(m);
  parallel_online_minibatch_dp_means::bind_epoc_solver(m);
  parallel_online_minibatch_dp_means::bind_gemm_epoc_solver(m);
}
