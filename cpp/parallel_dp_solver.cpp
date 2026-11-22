/**
 * C++ P-DP-Means (partition-and-parallel DP-Means) solver.
 *
 * Reimplements the paper_code `parallel_dp` algorithm with OpenMP chunk
 * parallelism instead of Python multiprocessing.Produces centres equivalent
 * to the reference when num_threads=1 vs processes=1.
 *
 * Reference: dependencies/pdc-dp-means/paper_code/dace_pdpmeans.py
 *   functions parallel_dp, parallel_dp_batch, dpvalidate,
 *   calc_dpmeans_objective.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gemm_distance.h"
#include "parallel_assign.h"

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// A proposed new centre with the global indices of points assigned to it
/// during intra-chunk dedup.
struct Candidate {
  std::vector<std::int64_t> member_indices;
  std::vector<double> center; // length d
};

/// Return value from a single call to parallel_dp_batch.
struct BatchResult {
  /// Label (nearest OLD centre index) for each point in the chunk.
  std::vector<std::int64_t> labels;
  /// New-centre candidates discovered in this chunk.
  std::vector<Candidate> candidates;
};

/// Return value from dpvalidate.
struct DpValidateResult {
  /// Accepted new centre vectors, row-major, shape (num_accepted, d).
  std::vector<double> accepted_centers;
  /// One label per *input* candidate (not per member).
  /// candidate_labels[i] is the cluster id for candidates[i].
  std::vector<std::int64_t> candidate_labels;
};

// ---------------------------------------------------------------------------
// Distance helpers
// ---------------------------------------------------------------------------

/// Squared Euclidean distance between two vectors of length d.
inline double sq_dist(const double *a, const double *b, int d) {
  double s = 0.0;
  for (int dim = 0; dim < d; ++dim) {
    double diff = a[dim] - b[dim];
    s += diff * diff;
  }
  return s;
}

/// Euclidean distance between two vectors of length d.
inline double euclidean_dist(const double *a, const double *b, int d) { return std::sqrt(sq_dist(a, b, d)); }

/// Data-point squared distance between a single point and a candidate centre.
inline double sq_dist_point_candidate(const double *point, const Candidate &cand, int d) { return sq_dist(point, cand.center.data(), d); }

/// Nearest centre for a single point (naive O(K·d) loop).
/// Returns {centre_index, squared_distance}.
std::pair<int, double> nearest_center_sq(const double *point, int d, const double *centers, int K) {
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
// compute_global_mean
// ---------------------------------------------------------------------------

/// Row-wise mean of the first `n` points (used for initial centre).
std::vector<double> compute_global_mean(const double *data, int n, int d) {
  std::vector<double> mean(d, 0.0);
  if (n == 0)
    return mean;
  for (int i = 0; i < n; ++i) {
    const double *row = data + static_cast<std::size_t>(i) * d;
    for (int dim = 0; dim < d; ++dim) {
      mean[dim] += row[dim];
    }
  }
  double inv = 1.0 / static_cast<double>(n);
  for (int dim = 0; dim < d; ++dim) {
    mean[dim] *= inv;
  }
  return mean;
}

// ---------------------------------------------------------------------------
// parallel_dp_batch  (naive distance path — no GEMM yet)
// ---------------------------------------------------------------------------

/// Per-chunk worker.  Matches paper_code parallel_dp_batch exactly.
///
/// Assignment uses *old* centres.  Points whose squared distance to the
/// nearest old centre exceeds `delta` become candidates for new clusters
/// (after intra-chunk dedup).
BatchResult parallel_dp_batch(const double *chunk_data, int chunk_size, int d, const double *centers, int K, double delta, std::int64_t label_start_idx) {
  BatchResult result;
  result.labels.resize(static_cast<std::size_t>(chunk_size));

  // Candidate-detection lambda (shared by both paths).
  auto process_candidates = [&](int i, const double *point, int best_idx, double best_sq) {
    result.labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(best_idx);

    if (best_sq > delta) {
      // Intra-chunk dedup: find the NEAREST already-proposed candidate
      // (matching Python pairwise_distances_argmin_min) and merge if
      // within threshold.
      // NOTE: the reference Python code compares unsquared Euclidean
      // distance against delta here (inconsistent with the main check
      // which squares first).  We replicate that behaviour exactly so
      // that num_threads=1 produces identical results to processes=1.
      double best_cand_sq = std::numeric_limits<double>::infinity();
      int best_cand_idx = -1;
      for (std::size_t ci = 0; ci < result.candidates.size(); ++ci) {
        double sq = sq_dist(point, result.candidates[ci].center.data(), d);
        if (sq < best_cand_sq) {
          best_cand_sq = sq;
          best_cand_idx = static_cast<int>(ci);
        }
      }
      if (best_cand_idx >= 0) {
        double d_eucl = std::sqrt(best_cand_sq);
        // -------- reference-inconsistency: unsquared vs squared ------
        if (d_eucl < delta) {
          result.candidates[static_cast<std::size_t>(best_cand_idx)].member_indices.push_back(label_start_idx + static_cast<std::int64_t>(i));
          return;
        }
      }

      // No nearby candidate — create a new one.
      Candidate cand;
      cand.member_indices.push_back(label_start_idx + static_cast<std::int64_t>(i));
      cand.center.assign(point, point + d);
      result.candidates.push_back(std::move(cand));
    }
  };

#ifdef HAS_CBLAS
  // -- GEMM fast path: one dgemm instead of O(chunk_size·K·d) naive loops.
  {
    std::vector<double> gram(static_cast<std::size_t>(chunk_size) * K);
    std::vector<double> xnorms(static_cast<std::size_t>(chunk_size));
    std::vector<double> cnorm2(static_cast<std::size_t>(K));

    gemm_data_centers_transposed(chunk_data, chunk_size, d, centers, K, gram.data());
    row_squared_norms(chunk_data, chunk_size, d, xnorms.data());
    center_squared_norms(centers, K, d, cnorm2.data());

    for (int i = 0; i < chunk_size; ++i) {
      auto [best_idx, best_sq] = sqdist_from_gram_row(gram.data() + static_cast<std::size_t>(i) * K, K, xnorms[static_cast<std::size_t>(i)], cnorm2.data());
      const double *point = chunk_data + static_cast<std::size_t>(i) * d;
      process_candidates(i, point, best_idx, best_sq);
    }
  }
#else
  // -- Naive path ----------------------------------------------------------
  for (int i = 0; i < chunk_size; ++i) {
    const double *point = chunk_data + static_cast<std::size_t>(i) * d;
    auto [best_idx, best_sq] = nearest_center_sq(point, d, centers, K);
    process_candidates(i, point, best_idx, best_sq);
  }
#endif

  return result;
}

// ---------------------------------------------------------------------------
// dpvalidate  — cross-chunk candidate deduplication
// ---------------------------------------------------------------------------

/// Merge candidates from all chunks: accept those whose squared distance to
/// every already-accepted new centre exceeds `delta`; merge the rest into
/// the nearest accepted centre.
///
/// Returns accepted centre vectors and flat label list matching the paper_code
/// dpvalidate output exactly.
///
/// The reference builds ``new_labels`` with *one entry per member*, then the
/// calling loop indexes it by *candidate* index — causing label mismatches
/// when any candidate has more than one member.  We replicate that quirk.
DpValidateResult dpvalidate(const std::vector<Candidate> &candidates, int current_K, int d, double delta) {
  DpValidateResult result;
  if (candidates.empty())
    return result;

  // First candidate is always accepted.
  result.accepted_centers = candidates[0].center; // copy
  // Reference: ``new_labels = [max_cluster]`` — ONE entry regardless of
  // candidate 0's member count.
  result.candidate_labels.push_back(static_cast<std::int64_t>(current_K));
  int num_accepted = 1;

  for (std::size_t i = 1; i < candidates.size(); ++i) {
    // Find nearest already-accepted centre.
    double best_sq = std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (int a = 0; a < num_accepted; ++a) {
      double sq = sq_dist(candidates[i].center.data(), result.accepted_centers.data() + static_cast<std::size_t>(a) * d, d);
      if (sq < best_sq) {
        best_sq = sq;
        best_idx = a;
      }
    }

    std::int64_t label;
    if (best_sq > delta) {
      // Accept as distinct new centre.
      label = static_cast<std::int64_t>(current_K + num_accepted);
      result.accepted_centers.insert(result.accepted_centers.end(), candidates[i].center.begin(), candidates[i].center.end());
      ++num_accepted;
    } else {
      // Merge into nearest accepted centre.
      label = static_cast<std::int64_t>(current_K + best_idx);
    }
    // Reference: ``new_labels += [label for x in centers[i][0]]`` —
    // expand to one entry per member (so the flat list has member-count
    // entries, not one-per-candidate).
    for (std::size_t m = 0; m < candidates[i].member_indices.size(); ++m) {
      result.candidate_labels.push_back(label);
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// calc_objective  (naive path)
// ---------------------------------------------------------------------------

/// DP-Means objective (matching paper_code reference):
///   sum_i min_c ||x_i - c||  +  K * delta.
/// NOTE: the reference uses Euclidean (non-squared) distances, which is
/// non-standard for DP-Means; we match it exactly for equivalence.
double calc_objective(const double *data, int n, int d, const double *centers, int K, double delta) {
  double total = 0.0;

#ifdef HAS_CBLAS
  // GEMM fast path.
  {
    std::vector<double> gram(static_cast<std::size_t>(n) * K);
    std::vector<double> xnorms(static_cast<std::size_t>(n));
    std::vector<double> cnorm2(static_cast<std::size_t>(K));

    gemm_data_centers_transposed(data, n, d, centers, K, gram.data());
    row_squared_norms(data, n, d, xnorms.data());
    center_squared_norms(centers, K, d, cnorm2.data());

    for (int i = 0; i < n; ++i) {
      auto [best_idx, best_sq] = sqdist_from_gram_row(gram.data() + static_cast<std::size_t>(i) * K, K, xnorms[static_cast<std::size_t>(i)], cnorm2.data());
      total += std::sqrt(std::max(0.0, best_sq));
    }
  }
#else
  // Naive path.
  for (int i = 0; i < n; ++i) {
    const double *point = data + static_cast<std::size_t>(i) * d;
    double best_sq = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
      double sq = sq_dist(point, centers + static_cast<std::size_t>(k) * d, d);
      if (sq < best_sq)
        best_sq = sq;
    }
    total += std::sqrt(best_sq);
  }
#endif

  total += static_cast<double>(K) * delta;
  return total;
}

} // namespace

// ===================================================================
// ParallelDPMeans
// ===================================================================

class ParallelDPMeans {
public:
  ParallelDPMeans() = default;

  /// Run the full partition-and-parallel DP-Means algorithm.
  ///
  /// \param features  (N, D) float64, C-contiguous.
  /// \param lambda_   Squared-distance threshold (delta).
  /// \param max_iter  Maximum outer iterations.
  /// \param num_threads  OpenMP threads (0 → omp_get_max_threads()).
  /// \return  (K, D) cluster centres.
  py::array_t<double> fit(py::array_t<double> features, double lambda_, int max_iter = 100, int num_threads = 0) {
    // -- 1. Extract buffer -------------------------------------------------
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

    double delta = lambda_;

    // -- 2. Resolve thread count -------------------------------------------
    int actual_threads = num_threads > 0 ? num_threads : omp_get_max_threads();
    actual_threads = std::max(1, std::min(actual_threads, n));

    // -- 3. Chunk -----------------------------------------------------------
    // Match reference: chunk_size = floor(N / processes), remainder dropped
    // from chunk processing (but still participates in objective and centre
    // recomputation via initial label=0).
    int chunk_size = n / actual_threads;
    int n_processed = chunk_size * actual_threads; // points that enter chunks

    // -- 4. Initialise ------------------------------------------------------
    // Single centre = global mean of ALL data (matching reference).
    std::vector<double> centers = compute_global_mean(data, n, d);
    int K = 1;

    // Labels for ALL points; remainder points keep label 0.
    std::vector<std::int64_t> labels(static_cast<std::size_t>(n), 0);

    double prev_obj = calc_objective(data, n, d, centers.data(), K, delta) / static_cast<double>(d * n);

    objective_history_.clear();
    objective_history_.push_back(prev_obj);

    // -- 5. Per-thread scratch (allocated once) ----------------------------
    // Each thread writes into its own slot so no synchronisation needed
    // inside the parallel region.
    std::vector<std::vector<std::int64_t>> thread_labels(static_cast<std::size_t>(actual_threads));
    std::vector<std::vector<Candidate>> thread_candidates(static_cast<std::size_t>(actual_threads));

    // -- 6. Outer iteration loop ------------------------------------------
    n_iter_ = 0;
    for (int iter = 0; iter < max_iter; ++iter) {
      // -- 6a. Parallel per-chunk batch -----------------------------------
#pragma omp parallel num_threads(actual_threads)
      {
        int tid = omp_get_thread_num();
        int start = tid * chunk_size;
        const double *chunk_data = data + static_cast<std::size_t>(start) * d;

        auto batch = parallel_dp_batch(chunk_data, chunk_size, d, centers.data(), K, delta, static_cast<std::int64_t>(start));

        thread_labels[static_cast<std::size_t>(tid)] = std::move(batch.labels);
        thread_candidates[static_cast<std::size_t>(tid)] = std::move(batch.candidates);
      }

      // -- 6b. Serial: collect labels from all threads -------------------
      for (int tid = 0; tid < actual_threads; ++tid) {
        const auto &tl = thread_labels[static_cast<std::size_t>(tid)];
        std::int64_t offset = static_cast<std::int64_t>(tid) * chunk_size;
        for (std::size_t j = 0; j < tl.size(); ++j) {
          labels[static_cast<std::size_t>(offset + static_cast<std::int64_t>(j))] = tl[j];
        }
      }

      // -- 6c. Serial: collect candidates from all threads ---------------
      std::vector<Candidate> all_candidates;
      for (int tid = 0; tid < actual_threads; ++tid) {
        auto &tc = thread_candidates[static_cast<std::size_t>(tid)];
        all_candidates.insert(all_candidates.end(), std::make_move_iterator(tc.begin()), std::make_move_iterator(tc.end()));
        tc.clear();
      }

      // -- 6d. Cross-chunk dedup -----------------------------------------
      auto dv = dpvalidate(all_candidates, K, d, delta);

      // -- 6e. Update labels for new-cluster founders --------------------
      if (!dv.candidate_labels.empty()) {
        // Append accepted centres.
        centers.insert(centers.end(), dv.accepted_centers.begin(), dv.accepted_centers.end());

        // Assign labels: one per input candidate, applied to all its
        // member points.  Matches the reference indexing (labelled by
        // candidate index, not flat member index).
        for (std::size_t ci = 0; ci < all_candidates.size(); ++ci) {
          std::int64_t lbl = dv.candidate_labels[ci];
          for (auto idx : all_candidates[ci].member_indices) {
            labels[static_cast<std::size_t>(idx)] = lbl;
          }
        }
      }

      K = static_cast<int>(centers.size()) / d;

      // -- 6f. Recompute centres as means --------------------------------
      {
        std::vector<double> sums(static_cast<std::size_t>(K * d), 0.0);
        std::vector<double> counts(static_cast<std::size_t>(K), 0.0);

        for (int i = 0; i < n; ++i) {
          std::int64_t c = labels[static_cast<std::size_t>(i)];
          if (c < 0 || c >= K)
            continue;
          counts[static_cast<std::size_t>(c)] += 1.0;
          const double *row = data + static_cast<std::size_t>(i) * d;
          double *sum_row = sums.data() + static_cast<std::size_t>(c) * d;
          for (int dim = 0; dim < d; ++dim) {
            sum_row[dim] += row[dim];
          }
        }

        for (int c = 0; c < K; ++c) {
          double cnt = counts[static_cast<std::size_t>(c)];
          if (cnt > 0.0) {
            double inv = 1.0 / cnt;
            double *center_row = centers.data() + static_cast<std::size_t>(c) * d;
            double *sum_row = sums.data() + static_cast<std::size_t>(c) * d;
            for (int dim = 0; dim < d; ++dim) {
              center_row[dim] = sum_row[dim] * inv;
            }
          }
          // If count == 0, keep the old centre (should be rare).
        }
      }

      // -- 6g. Convergence check ----------------------------------------
      double cur_obj = calc_objective(data, n, d, centers.data(), K, delta) / static_cast<double>(d * n);
      objective_history_.push_back(cur_obj);

      double delta_obj = std::abs(prev_obj - cur_obj);
      prev_obj = cur_obj;
      n_iter_ = iter + 1;

      if (delta_obj < 1e-4) {
        break;
      }
    }

    // -- 7. Return centres -----------------------------------------------
    auto result = py::array_t<double>({K, d});
    std::copy(centers.begin(), centers.end(), result.mutable_data());
    return result;
  }

  // -- Debug / read-only properties ---------------------------------------
  int n_iter_ = 0;
  std::vector<double> objective_history_;

private:
};

// ===================================================================
// pybind11 binding
// ===================================================================

namespace parallel_online_minibatch_dp_means {

void bind_parallel_dp_solver(py::module_ &m) {
  py::class_<ParallelDPMeans>(m, "ParallelDPMeans")
      .def(py::init<>())
      .def("fit", &ParallelDPMeans::fit, py::arg("features"), py::arg("lambda_"), py::arg("max_iter") = 100, py::arg("num_threads") = 0)
      .def_property_readonly("n_iter_", [](const ParallelDPMeans &s) { return s.n_iter_; })
      .def_property_readonly("objective_history_", [](const ParallelDPMeans &s) { return s.objective_history_; });
}

} // namespace parallel_online_minibatch_dp_means
