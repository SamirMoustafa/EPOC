/**
 * C++ DC-DP-Means (ddp_nopar) solver.
 *
 * Ports paper_code ddp_nopar(): farthest-point cluster creation (≤1 per
 * iteration), Euclidean-distance objective, convergence at |Δobj|/(d·N) < 3e-5.
 *
 * Reference: dace_pdpmeans.py:200-224.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dpmeans_common.h"

#ifdef HAS_CBLAS
#  include "gemm_distance.h"
#endif

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------------------
// ddp_nopar core
// ---------------------------------------------------------------------------

std::vector<double> ddp_nopar_core(const double *data, int n, int d, double delta, int max_iter) {
  // Init: single centre = global mean.
  std::vector<double> centers = compute_mean(data, n, d);
  int K = 1;

  std::vector<std::int64_t> labels(static_cast<std::size_t>(n), 0);

  double prev_obj = calc_objective_euclidean(data, n, d, centers.data(), K, delta) / static_cast<double>(d * n);

  for (int iter = 0; iter < max_iter; ++iter) {
    // -- Batch E-step: assign + track farthest ----------------------------
    double max_sq = -1.0;
    int max_row = -1;

#ifdef HAS_CBLAS
    {
      std::vector<double> gram(static_cast<std::size_t>(n) * K);
      std::vector<double> xnorms(static_cast<std::size_t>(n));
      std::vector<double> cnorm2(static_cast<std::size_t>(K));

      gemm_data_centers_transposed(data, n, d, centers.data(), K, gram.data());
      row_squared_norms(data, n, d, xnorms.data());
      center_squared_norms(centers.data(), K, d, cnorm2.data());

      for (int i = 0; i < n; ++i) {
        auto [best_idx, best_sq] = sqdist_from_gram_row(gram.data() + static_cast<std::size_t>(i) * K, K, xnorms[static_cast<std::size_t>(i)], cnorm2.data());
        labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(best_idx);
        if (best_sq > max_sq) {
          max_sq = best_sq;
          max_row = i;
        }
      }
    }
#else
    for (int i = 0; i < n; ++i) {
      const double *point = data + static_cast<std::size_t>(i) * d;
      auto [best_idx, best_sq] = nearest_center_sq(point, d, centers.data(), K);
      labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(best_idx);
      if (best_sq > max_sq) {
        max_sq = best_sq;
        max_row = i;
      }
    }
#endif

    // -- New cluster check ------------------------------------------------
    if (max_row >= 0 && max_sq > delta) {
      const double *fp = data + static_cast<std::size_t>(max_row) * d;
      centers.insert(centers.end(), fp, fp + d);
      labels[static_cast<std::size_t>(max_row)] = static_cast<std::int64_t>(K);
      ++K;
    }

    // -- M-step -----------------------------------------------------------
    recompute_centers_as_means(data, n, d, labels, K, centers);

    // -- Convergence ------------------------------------------------------
    double cur_obj = calc_objective_euclidean(data, n, d, centers.data(), K, delta) / static_cast<double>(d * n);
    double delta_obj = std::abs(prev_obj - cur_obj);
    prev_obj = cur_obj;

    if (delta_obj < 3e-5)
      break;
  }

  return centers;
}

} // namespace

// ===================================================================
// DdpNoparMeans
// ===================================================================

class DdpNoparMeans {
public:
  DdpNoparMeans() = default;

  py::array_t<double> fit(py::array_t<double> features, double lambda_, int max_iter = 400) {
    auto buf = features.request();
    if (buf.ndim != 2)
      throw std::runtime_error("fit: features must be 2-D");
    const auto *data = static_cast<const double *>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    int d = static_cast<int>(buf.shape[1]);
    if (n == 0)
      throw std::runtime_error("fit: features must have at least 1 row");

    std::vector<double> centers = ddp_nopar_core(data, n, d, lambda_, max_iter);

    int K = static_cast<int>(centers.size()) / d;
    auto result = py::array_t<double>({K, d});
    std::copy(centers.begin(), centers.end(), result.mutable_data());
    return result;
  }
};

// ===================================================================
// pybind11 binding
// ===================================================================

namespace parallel_online_minibatch_dp_means {

void bind_ddp_nopar_solver(py::module_ &m) { py::class_<DdpNoparMeans>(m, "DdpNoparMeans").def(py::init<>()).def("fit", &DdpNoparMeans::fit, py::arg("features"), py::arg("lambda_"), py::arg("max_iter") = 400); }

} // namespace parallel_online_minibatch_dp_means
