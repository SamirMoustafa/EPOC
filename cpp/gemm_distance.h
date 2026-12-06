/** Shared GEMM distance kernels (||x-c||^2 via one cblas_dgemm; Section 4.7). */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "blas_config.h"
#include "parallel_assign.h"

#ifdef HAS_CBLAS

inline double row_squared_norms(const double *data, int n, int d, double *out) {
  // Squared norms; their max feeds the rounding bound eta (Lemma 4.16).
  double max_sq = 0.0;
#  pragma omp parallel for if (use_parallel(n)) reduction(max : max_sq) schedule(static)
  for (int i = 0; i < n; ++i) {
    const double *point = data + static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
    double sq = 0.0;
    for (int dim = 0; dim < d; ++dim) {
      sq += point[dim] * point[dim];
    }
    out[static_cast<std::size_t>(i)] = sq;
    max_sq = std::max(max_sq, sq);
  }
  return max_sq;
}

inline double center_squared_norms(const double *centers, int k, int d, double *out) {
  double max_sq = 0.0;
  for (int c = 0; c < k; ++c) {
    const double *center = centers + static_cast<std::size_t>(c) * static_cast<std::size_t>(d);
    double sq = 0.0;
    for (int dim = 0; dim < d; ++dim) {
      sq += center[dim] * center[dim];
    }
    out[static_cast<std::size_t>(c)] = sq;
    max_sq = std::max(max_sq, sq);
  }
  return max_sq;
}

inline void gemm_data_centers_transposed(const double *data, int n, int d, const double *centers, int k, double *gram) {
  // G = X * C^T (n x K), one optimized GEMM instead of n*K naive loops.
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, k, d, 1.0, data, d, centers, d, 0.0, gram, k);
}

inline double gemm_distance_eta(int d, double max_xnorm2, double max_cnorm2) {
  // Lemma 4.16: |computed sq - exact sq| <= eta_sq = C_g * d * eps * M^2
  // with M^2 = max squared norm and generous constant C_g = 8 (the sharp
  // bound is ~4*(d+2)*eps*M^2). Distance error: |sqrt a - sqrt b| <=
  // sqrt(|a - b|), hence eta = sqrt(eta_sq).
  const double m2 = std::max(max_xnorm2, max_cnorm2);
  const double eta_sq = 8.0 * static_cast<double>(d + 4) * std::numeric_limits<double>::epsilon() * m2;
  return std::sqrt(eta_sq);
}

inline std::pair<int, double> sqdist_from_gram_row(const double *gram_row, int k, double xn, const double *cnorm2) {
  double best = std::numeric_limits<double>::infinity();
  int best_idx = 0;
  for (int c = 0; c < k; ++c) {
    const double sq = std::max(0.0, xn + cnorm2[static_cast<std::size_t>(c)] - 2.0 * gram_row[c]);
    if (sq < best) {
      best = sq;
      best_idx = c;
    }
  }
  return {best_idx, best};
}

struct SqDistArgmin2 {
  int best_idx;
  double best_sq;
  double second_sq;
};

inline SqDistArgmin2 sqdist_argmin2_from_gram_row(const double *gram_row, int k, double xn, const double *cnorm2) {
  double best = std::numeric_limits<double>::infinity();
  double second = std::numeric_limits<double>::infinity();
  int best_idx = 0;
  for (int c = 0; c < k; ++c) {
    const double sq = std::max(0.0, xn + cnorm2[static_cast<std::size_t>(c)] - 2.0 * gram_row[c]);
    if (sq < best) {
      second = best;
      best = sq;
      best_idx = c;
    } else if (sq < second) {
      second = sq;
    }
  }
  return {best_idx, best, second};
}

#endif
