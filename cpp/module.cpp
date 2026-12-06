/**
 * pybind11 module for the EPOC C++ engine.
 *
 * gemm_epoc_solver.cpp implements GEMM-EPOC and registers itself here.
 * Compiled via pybind11 -> epoc._solver_cpp
 */

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace epoc {

void bind_gemm_epoc_solver(py::module_ &m);

} // namespace epoc

PYBIND11_MODULE(_solver_cpp, m) {
  m.doc() = "C++ engine for EPOC: Exact Parallel Online Clustering (GEMM-EPOC)";
  epoc::bind_gemm_epoc_solver(m);
}
