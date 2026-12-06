/** Shared helpers for DP-Means solvers.
 *
 * Extracted from parallel_dp_solver.cpp and dace_solver.cpp to avoid
 * duplication across the growing set of C++ solvers.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

/// Squared Euclidean distance between two vectors of length d.
inline double sq_dist(const double *a, const double *b, int d) {
  double s = 0.0;
  for (int dim = 0; dim < d; ++dim) {
    double diff = a[dim] - b[dim];
    s += diff * diff;
  }
  return s;
}

/// Nearest centre for a single point (naive O(K·d) loop).
/// Returns {centre_index, squared_distance}.
inline std::pair<int, double> nearest_center_sq(const double *point, int d, const double *centers, int K) {
  double best_sq = std::numeric_limits<double>::infinity();
  int best_idx = 0;
  for (int k = 0; k < K; ++k) {
    double sq_val = sq_dist(point, centers + k * d, d);
    if (sq_val < best_sq) {
      best_sq = sq_val;
      best_idx = k;
    }
  }
  return {best_idx, best_sq};
}

/// Row-wise mean of n points of dimension d (used for initial centre).
inline std::vector<double> compute_mean(const double *data, int n, int d) {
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

/// DP-Means objective matching paper_code ``calc_dpmeans_objective``:
///   sum_i min_c ||x_i - c||  +  K * delta.
///
/// NOTE: uses Euclidean (non-squared) distances — matches the reference
/// exactly.  This is non-standard for DP-Means (which typically uses
/// squared distances), but we replicate the paper_code behaviour.
inline double calc_objective_euclidean(const double *data, int n, int d, const double *centers, int K, double delta) {
  double total = 0.0;
  for (int i = 0; i < n; ++i) {
    const double *point = data + static_cast<std::size_t>(i) * d;
    auto [best_idx, best_sq] = nearest_center_sq(point, d, centers, K);
    (void)best_idx;
    total += std::sqrt(std::max(0.0, best_sq));
  }
  total += static_cast<double>(K) * delta;
  return total;
}

/// Recompute cluster centres as the mean of their assigned points.
/// `labels` has length n with values in [0, K).  Returns new centres
/// row-major (K * d).  Empty clusters keep their old centre.
inline void recompute_centers_as_means(const double *data, int n, int d, const std::vector<std::int64_t> &labels, int K, std::vector<double> &centers) {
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
