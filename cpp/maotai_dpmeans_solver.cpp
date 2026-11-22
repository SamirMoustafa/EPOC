/**
 * C++ maotai-equivalent DP-Means solver.
 *
 * Ports the R maotai::dpmeans algorithm: sequential point-by-point assignment
 * with mid-iteration cluster creation, optional ``permute_order`` (Fisher-Yates
 * shuffle per iteration), and convergence on absolute objective change < 1e-6.
 *
 * Used by the ``dp_means`` branch in scripts/run_experiments.py (replaces rpy2/maotai).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dpmeans_common.h"

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------------------
// maotai sequential DP-Means core
// ---------------------------------------------------------------------------

std::vector<double> maotai_dpmeans_core(const double *data, int n, int d, double lambda, int max_iter, bool permute_order, int seed) {
  // Init: single centre = global mean.
  std::vector<double> centers = compute_mean(data, n, d);
  int K = 1;

  std::vector<std::int64_t> labels(static_cast<std::size_t>(n), 0);

  // Initial objective.
  double obj_old = calc_objective_euclidean(data, n, d, centers.data(), K, lambda);

  // RNG for permute_order.
  std::mt19937 rng(seed >= 0 ? static_cast<unsigned>(seed) : std::random_device{}());
  std::vector<int> order(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    order[static_cast<std::size_t>(i)] = i;

  for (int iter = 0; iter < max_iter; ++iter) {
    // -- Shuffle point order if permute_order ----------------------------
    if (permute_order) {
      // Fisher-Yates shuffle.
      for (int i = n - 1; i > 0; --i) {
        std::uniform_int_distribution<int> dist(0, i);
        int j = dist(rng);
        std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(j)]);
      }
    } else {
      // Identity order.
      for (int i = 0; i < n; ++i)
        order[static_cast<std::size_t>(i)] = i;
    }

    // -- Sequential assignment --------------------------------------------
    for (int idx = 0; idx < n; ++idx) {
      int i = order[static_cast<std::size_t>(idx)];
      const double *point = data + static_cast<std::size_t>(i) * d;
      auto [best_idx, best_sq] = nearest_center_sq(point, d, centers.data(), K);

      if (best_sq > lambda) {
        // Create new cluster at this point.
        centers.insert(centers.end(), point, point + d);
        labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(K);
        ++K;
      } else {
        labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(best_idx);
      }
    }

    // -- Compact relabel + recompute centres in one pass ------------------
    {
      std::unordered_map<std::int64_t, std::int64_t> label_map;
      std::int64_t next = 0;
      for (int i = 0; i < n; ++i) {
        auto lb = labels[static_cast<std::size_t>(i)];
        auto it = label_map.find(lb);
        if (it == label_map.end()) {
          label_map[lb] = next;
          labels[static_cast<std::size_t>(i)] = next;
          ++next;
        } else {
          labels[static_cast<std::size_t>(i)] = it->second;
        }
      }
      K = static_cast<int>(next);

      // Recompute centres as means.
      centers.assign(static_cast<std::size_t>(K) * static_cast<std::size_t>(d), 0.0);
      std::vector<double> counts(static_cast<std::size_t>(K), 0.0);
      for (int i = 0; i < n; ++i) {
        auto c = labels[static_cast<std::size_t>(i)];
        counts[static_cast<std::size_t>(c)] += 1.0;
        const double *row = data + static_cast<std::size_t>(i) * d;
        double *dst = centers.data() + static_cast<std::size_t>(c) * d;
        for (int dim = 0; dim < d; ++dim)
          dst[dim] += row[dim];
      }
      for (int c = 0; c < K; ++c) {
        double cnt = counts[static_cast<std::size_t>(c)];
        if (cnt > 0.0) {
          double inv = 1.0 / cnt;
          double *dst = centers.data() + static_cast<std::size_t>(c) * d;
          for (int dim = 0; dim < d; ++dim)
            dst[dim] *= inv;
        }
      }
    }

    // -- Convergence check ------------------------------------------------
    double obj_new = calc_objective_euclidean(data, n, d, centers.data(), K, lambda);
    if (std::abs(obj_old - obj_new) < 1e-6)
      break;
    obj_old = obj_new;
  }

  return centers;
}

} // namespace

// ===================================================================
// MaotaiDPMeans
// ===================================================================

class MaotaiDPMeans {
public:
  MaotaiDPMeans() = default;

  py::array_t<double> fit(py::array_t<double> features, double lambda_, int max_iter = 100, bool permute_order = true, int seed = 0) {
    auto buf = features.request();
    if (buf.ndim != 2)
      throw std::runtime_error("fit: features must be 2-D");
    const auto *data = static_cast<const double *>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    int d = static_cast<int>(buf.shape[1]);
    if (n == 0)
      throw std::runtime_error("fit: features must have at least 1 row");

    std::vector<double> centers = maotai_dpmeans_core(data, n, d, lambda_, max_iter, permute_order, seed);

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

void bind_maotai_dpmeans_solver(py::module_ &m) { py::class_<MaotaiDPMeans>(m, "MaotaiDPMeans").def(py::init<>()).def("fit", &MaotaiDPMeans::fit, py::arg("features"), py::arg("lambda_"), py::arg("max_iter") = 100, py::arg("permute_order") = true, py::arg("seed") = 0); }

} // namespace parallel_online_minibatch_dp_means
