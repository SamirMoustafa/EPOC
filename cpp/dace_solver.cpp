/**
 * C++ DACE solver (Jiang et al., Bioinformatics 2017).
 *
 * DACE: scalable DP-means for clustering extremely large sequence data
 * (generalized here beyond sequences). Reimplements paper_code DACE()
 * and DACE_DDP_SPAWN() with Annoy spatial partitioning and OpenMP
 * per-chunk parallelism, replacing Python multiprocessing.Process +
 * rpy2 maotai / sklearn DPMeans workers.
 *
 * Reference: dace_pdpmeans.py functions DACE, DACE_DDP_SPAWN,
 *   dpmeans_chunk, dpmeans_chunk_ddp_spawn.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dace_partition.h"
#include "gemm_distance.h"
#include "parallel_assign.h"

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------------------
// Distance helpers (reused from parallel_dp_solver.cpp pattern)
// ---------------------------------------------------------------------------

inline double sq_dist(const double *a, const double *b, int d) {
  double s = 0.0;
  for (int dim = 0; dim < d; ++dim) {
    double diff = a[dim] - b[dim];
    s += diff * diff;
  }
  return s;
}

inline std::pair<int, double> nearest_center_sq(const double *point, int d, const double *centers, int K) {
  double best_sq = std::numeric_limits<double>::infinity();
  int best_idx = 0;
  for (int k = 0; k < K; ++k) {
    double sq = sq_dist(point, centers + k * d, d);
    if (sq < best_sq) {
      best_sq = sq;
      best_idx = k;
    }
  }
  return {best_idx, best_sq};
}

// ---------------------------------------------------------------------------
// compute_mean
// ---------------------------------------------------------------------------

std::vector<double> compute_mean(const double *data, int n, int d) {
  std::vector<double> mean(static_cast<std::size_t>(d), 0.0);
  if (n == 0)
    return mean;
  for (int i = 0; i < n; ++i) {
    const double *row = data + static_cast<std::size_t>(i) * d;
    for (int dim = 0; dim < d; ++dim)
      mean[static_cast<std::size_t>(dim)] += row[dim];
  }
  double inv = 1.0 / static_cast<double>(n);
  for (int dim = 0; dim < d; ++dim)
    mean[static_cast<std::size_t>(dim)] *= inv;
  return mean;
}

// ---------------------------------------------------------------------------
// Subroutine 1: maotai-equivalent sequential DP-Means
// ---------------------------------------------------------------------------

/// Run maotai-style sequential DP-Means on one chunk.
///
/// Matches the patched ``_patched_dpmeans_chunk`` behaviour: start from the
/// global mean, create a new cluster whenever a point's squared distance to
/// every existing centre exceeds ``lambda``, recompute centres as means, and
/// stop when the absolute change in the DP-Means objective falls below 1e-6
/// (or after max_iter=1234).
///
/// Returns centre vectors, row-major, shape (K, d).
std::vector<double> maotai_dpmeans_chunk(const double *data, int n, int d, double lambda, int max_iter) {
  // Init: single centre = global mean.
  std::vector<double> centers = compute_mean(data, n, d);
  int K = 1;

  std::vector<std::int64_t> labels(static_cast<std::size_t>(n), 0);

  // Initial objective.
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    const double *p = data + static_cast<std::size_t>(i) * d;
    double sq = sq_dist(p, centers.data(), d);
    sum_sq += sq;
  }
  double obj_old = sum_sq + static_cast<double>(K) * lambda;

  for (int iter = 0; iter < max_iter; ++iter) {
    // -- Sequential assignment ---------------------------------------------
    for (int i = 0; i < n; ++i) {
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

    // -- Compact relabel ---------------------------------------------------
    // Map old labels → 0..(K_used-1) in order of first appearance.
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
      // Remap centres: compact centre array.
      std::vector<double> new_centers(static_cast<std::size_t>(next) * static_cast<std::size_t>(d), 0.0);
      std::vector<double> counts(static_cast<std::size_t>(next), 0.0);
      for (int i = 0; i < n; ++i) {
        auto c = labels[static_cast<std::size_t>(i)];
        counts[static_cast<std::size_t>(c)] += 1.0;
        const double *row = data + static_cast<std::size_t>(i) * d;
        double *dst = new_centers.data() + static_cast<std::size_t>(c) * d;
        for (int dim = 0; dim < d; ++dim)
          dst[dim] += row[dim];
      }
      for (int c = 0; c < static_cast<int>(next); ++c) {
        double cnt = counts[static_cast<std::size_t>(c)];
        if (cnt > 0.0) {
          double inv = 1.0 / cnt;
          double *dst = new_centers.data() + static_cast<std::size_t>(c) * d;
          for (int dim = 0; dim < d; ++dim)
            dst[dim] *= inv;
        }
      }
      centers = std::move(new_centers);
      K = static_cast<int>(next);
    }

    // -- Recompute objective -----------------------------------------------
    sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
      const double *p = data + static_cast<std::size_t>(i) * d;
      std::int64_t c = labels[static_cast<std::size_t>(i)];
      double sq = sq_dist(p, centers.data() + static_cast<std::size_t>(c) * d, d);
      sum_sq += sq;
    }
    double obj_new = sum_sq + static_cast<double>(K) * lambda;

    if (std::abs(obj_old - obj_new) < 1e-6)
      break;
    obj_old = obj_new;
  }

  return centers;
}

// ---------------------------------------------------------------------------
// Subroutine 2: sklearn-style Lloyd DP-Means (batch)
// ---------------------------------------------------------------------------

/// Run sklearn-compatible Lloyd-style DP-Means on one chunk.
///
/// Matches ``DPMeans(init="k-means++", n_clusters=1, n_init=1, delta=delta,
/// max_iter=500)`` with a reproducible seed.
///
/// Starting from a single random data point (k-means++ with n_clusters=1),
/// batch-assign all points, create at most one new cluster per iteration
/// at the farthest qualifying point, recompute centres as means, and stop
/// when the maximum centre shift drops below 1e-4.
///
/// Returns centre vectors, row-major, shape (K, d).
std::vector<double> sklearn_dpmeans_chunk(const double *data, int n, int d, double delta, int max_iter, int seed) {
  if (n == 0)
    return {};

  // -- k-means++ init with n_clusters=1 → pick one random data point -----
  std::mt19937 rng(seed >= 0 ? static_cast<unsigned>(seed) : std::random_device{}());
  int init_idx = std::uniform_int_distribution<int>(0, n - 1)(rng);
  std::vector<double> centers(data + static_cast<std::size_t>(init_idx) * d, data + static_cast<std::size_t>(init_idx) * d + d);
  int K = 1;

  std::vector<std::int64_t> labels(static_cast<std::size_t>(n), 0);

  for (int iter = 0; iter < max_iter; ++iter) {
    // -- Batch E-step ------------------------------------------------------
    double max_sq = -1.0;
    int max_row = -1;

#ifdef HAS_CBLAS
    // GEMM fast path.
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
    // Naive path.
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

    // -- New cluster check -------------------------------------------------
    bool created = false;
    if (max_row >= 0 && max_sq > delta) {
      const double *fp = data + static_cast<std::size_t>(max_row) * d;
      centers.insert(centers.end(), fp, fp + d);
      labels[static_cast<std::size_t>(max_row)] = static_cast<std::int64_t>(K);
      ++K;
      created = true;
    }

    // -- M-step: recompute centres as means --------------------------------
    std::vector<double> old_centers = centers; // snapshot for shift check
    {
      std::vector<double> sums(static_cast<std::size_t>(K) * static_cast<std::size_t>(d), 0.0);
      std::vector<double> counts(static_cast<std::size_t>(K), 0.0);
      for (int i = 0; i < n; ++i) {
        auto c = labels[static_cast<std::size_t>(i)];
        if (c < 0 || c >= K)
          continue;
        counts[static_cast<std::size_t>(c)] += 1.0;
        const double *row = data + static_cast<std::size_t>(i) * d;
        double *dst = sums.data() + static_cast<std::size_t>(c) * d;
        for (int dim = 0; dim < d; ++dim)
          dst[dim] += row[dim];
      }
      for (int c = 0; c < K; ++c) {
        double cnt = counts[static_cast<std::size_t>(c)];
        if (cnt > 0.0) {
          double inv = 1.0 / cnt;
          double *dst = centers.data() + static_cast<std::size_t>(c) * d;
          double *src = sums.data() + static_cast<std::size_t>(c) * d;
          for (int dim = 0; dim < d; ++dim)
            dst[dim] = src[dim] * inv;
        }
      }
    }

    // -- Convergence check (max centre shift) ------------------------------
    if (!created) {
      double max_shift = 0.0;
      // Compare only the first K centres that existed before M-step.
      int n_old = K; // unchanged if no new cluster created
      for (int c = 0; c < n_old; ++c) {
        double sq_shift = sq_dist(centers.data() + static_cast<std::size_t>(c) * d, old_centers.data() + static_cast<std::size_t>(c) * d, d);
        if (sq_shift > max_shift)
          max_shift = sq_shift;
      }
      if (std::sqrt(max_shift) < 1e-4)
        break;
    }
  }

  return centers;
}

} // namespace

// ===================================================================
// DACEMeans  (orchestrator + pybind11)
// ===================================================================

class DACEMeans {
public:
  DACEMeans() = default;

  py::array_t<double> fit(py::array_t<double> features, double lambda_, int num_partitions, const std::string &subroutine, int num_threads = 0, int max_iter = -1, int seed = -1) {
    // -- 1. Extract buffer --------------------------------------------------
    auto buf = features.request();
    if (buf.ndim != 2) {
      throw std::runtime_error("fit: features must be 2-D (n_points, n_dims)");
    }
    const auto *data = static_cast<const double *>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    int d = static_cast<int>(buf.shape[1]);

    if (n == 0) {
      throw std::runtime_error("fit: features must have at least 1 row");
    }
    if (num_partitions < 1) {
      throw std::runtime_error("fit: num_partitions must be >= 1");
    }
    if (subroutine != "maotai" && subroutine != "sklearn") {
      throw std::runtime_error("fit: subroutine must be \"maotai\" or \"sklearn\"");
    }

    // -- 2. Default max_iter per subroutine ---------------------------------
    if (max_iter <= 0)
      max_iter = (subroutine == "maotai" ? 1234 : 500);

    int actual_threads = num_threads > 0 ? num_threads : omp_get_max_threads();
    actual_threads = std::max(1, std::min(actual_threads, num_partitions));

    // -- 3. Partition -------------------------------------------------------
    auto part_labels = dace_partition(data, n, d, num_partitions);

    // Build per-partition point-index lists.
    std::vector<std::vector<int>> part_members(static_cast<std::size_t>(num_partitions));
    partition_sizes_.resize(static_cast<std::size_t>(num_partitions), 0);
    for (int i = 0; i < n; ++i) {
      int p = part_labels[static_cast<std::size_t>(i)];
      part_members[static_cast<std::size_t>(p)].push_back(i);
    }
    for (int p = 0; p < num_partitions; ++p)
      partition_sizes_[static_cast<std::size_t>(p)] = static_cast<int>(part_members[static_cast<std::size_t>(p)].size());

    n_partitions_ = num_partitions;

    // -- 4. Per-partition chunk subroutines (OpenMP) ------------------------
    // Each thread's output: a vector<double> of concatenated chunk centres.
    std::vector<std::vector<double>> thread_outputs(static_cast<std::size_t>(actual_threads));

#pragma omp parallel num_threads(actual_threads)
    {
      int tid = omp_get_thread_num();
      auto &output = thread_outputs[static_cast<std::size_t>(tid)];

#pragma omp for schedule(dynamic)
      for (int p = 0; p < num_partitions; ++p) {
        const auto &members = part_members[static_cast<std::size_t>(p)];
        int pn = static_cast<int>(members.size());
        if (pn == 0)
          continue;

        // Copy chunk data into contiguous buffer.
        std::vector<double> chunk(static_cast<std::size_t>(pn) * static_cast<std::size_t>(d));
        for (int j = 0; j < pn; ++j) {
          int orig_idx = members[static_cast<std::size_t>(j)];
          const double *src = data + static_cast<std::size_t>(orig_idx) * d;
          double *dst = chunk.data() + static_cast<std::size_t>(j) * d;
          for (int dim = 0; dim < d; ++dim)
            dst[dim] = src[dim];
        }

        std::vector<double> chunk_centers;
        if (subroutine == "maotai") {
          chunk_centers = maotai_dpmeans_chunk(chunk.data(), pn, d, lambda_, max_iter);
        } else {
          // Each chunk gets a different seed derived from partition index.
          int chunk_seed = seed >= 0 ? seed + p : -1;
          chunk_centers = sklearn_dpmeans_chunk(chunk.data(), pn, d, lambda_, max_iter, chunk_seed);
        }

        // Append to thread-local output (no lock needed).
        output.insert(output.end(), chunk_centers.begin(), chunk_centers.end());
      }
    }

    // -- 5. Serial vstack --------------------------------------------------
    int total_k = 0;
    for (const auto &to : thread_outputs)
      total_k += static_cast<int>(to.size()) / d;

    auto result = py::array_t<double>({total_k, d});
    double *out = result.mutable_data();
    std::size_t offset = 0;
    for (const auto &to : thread_outputs) {
      std::size_t nbytes = to.size() * sizeof(double);
      std::memcpy(out + offset, to.data(), nbytes);
      offset += to.size();
    }

    return result;
  }

  // -- Debug properties ---------------------------------------------------
  int n_partitions_ = 0;
  std::vector<int> partition_sizes_;

private:
};

// ===================================================================
// pybind11 binding
// ===================================================================

namespace parallel_online_minibatch_dp_means {

void bind_dace_solver(py::module_ &m) {
  py::class_<DACEMeans>(m, "DACEMeans")
      .def(py::init<>())
      .def("fit", &DACEMeans::fit, py::arg("features"), py::arg("lambda_"), py::arg("num_partitions"), py::arg("subroutine"), py::arg("num_threads") = 0, py::arg("max_iter") = -1, py::arg("seed") = -1)
      .def_property_readonly("n_partitions_", [](const DACEMeans &s) { return s.n_partitions_; })
      .def_property_readonly("partition_sizes_", [](const DACEMeans &s) { return s.partition_sizes_; });
}

} // namespace parallel_online_minibatch_dp_means
