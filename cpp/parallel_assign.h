/** Shared OpenMP helper for parallel nearest-label assignment. */

#pragma once

#include <cstdint>
#include <omp.h>
#include <tuple>
#include <utility>
#include <vector>

constexpr int PARALLEL_MIN_POINTS = 256;

inline bool use_parallel(int n) { return n >= PARALLEL_MIN_POINTS && omp_get_max_threads() >= 2; }

template <typename AssignOne> auto parallel_label_assign(int n, AssignOne assign_one) -> std::tuple<std::vector<std::int64_t>, double, int> {
  std::vector<std::int64_t> labels(static_cast<std::size_t>(n));
  double worst_sq = -1.0;
  int worst_row = 0;

#pragma omp parallel if (use_parallel(n))
  {
    double local_worst_sq = -1.0;
    int local_worst_row = 0;
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i) {
      auto [idx, sq] = assign_one(i);
      labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(idx);
      if (sq > local_worst_sq) {
        local_worst_sq = sq;
        local_worst_row = i;
      }
    }
#pragma omp critical
    {
      if (local_worst_sq > worst_sq) {
        worst_sq = local_worst_sq;
        worst_row = local_worst_row;
      }
    }
  }

  return {std::move(labels), worst_sq, worst_row};
}
