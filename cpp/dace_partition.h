/** Annoy-based spatial partition matching paper_code DACE / DACE_DDP_SPAWN.
 *
 * Reference: dace_pdpmeans.py:145-171 (identical in all three DACE variants).
 *
 * Builds an AnnoyIndex(f, "euclidean") with 10 trees, then performs a greedy
 * BFS partition: each chunk grows from a seed point by scooping up its
 * nearest neighbours until it reaches its quota.
 */

#pragma once

#include "third_party/annoy/annoylib.h"
#include "third_party/annoy/kissrandom.h"

#include <vector>

/// Build an Annoy index on `data` (n × d, row-major double) and greedily
/// partition into `num_partitions` spatially-coherent chunks.
///
/// Returns `labels[n]` where labels[i] ∈ [0, num_partitions).
///
/// Sizes: partitions 0..P-2 get floor(n / P) points; partition P-1 also
/// absorbs the remainder (n % P).  Matches the Python reference exactly.
inline std::vector<int> dace_partition(const double *data, int n, int d, int num_partitions) {
  using AnnoyIndex = Annoy::AnnoyIndex<int, float, Annoy::Euclidean, Annoy::Kiss32Random, Annoy::AnnoyIndexSingleThreadedBuildPolicy>;

  // ---- 1. Build Annoy index ------------------------------------------------
  AnnoyIndex idx(d);
  for (int i = 0; i < n; ++i) {
    // Annoy expects float; our data is double.  The cast is harmless —
    // Annoy is only used for approximate neighbour ordering; exact
    // distances are computed by the per-chunk subroutines.
    std::vector<float> v(static_cast<std::size_t>(d));
    const double *row = data + static_cast<std::size_t>(i) * d;
    for (int dim = 0; dim < d; ++dim)
      v[static_cast<std::size_t>(dim)] = static_cast<float>(row[dim]);
    idx.add_item(i, v.data());
  }
  idx.build(10); // 10 trees (matches Python)

  // ---- 2. Greedy BFS partition ---------------------------------------------
  std::vector<int> labels(static_cast<std::size_t>(n), -1);
  int chunk_size = n / num_partitions;
  int min_idx = 0;

  for (int p = 0; p < num_partitions; ++p) {
    int target = chunk_size;
    if (p == num_partitions - 1)
      target += n % num_partitions;

    // get_nns_by_item returns neighbours sorted by increasing distance.
    // search_k = -1 → default (n * n_trees).
    std::vector<int> neighbors;
    idx.get_nns_by_item(min_idx, static_cast<std::size_t>(n), -1, &neighbors, nullptr);

    int assigned = 0;
    for (int ni : neighbors) {
      if (labels[static_cast<std::size_t>(ni)] == -1) {
        labels[static_cast<std::size_t>(ni)] = p;
        if (++assigned >= target)
          break;
      }
    }

    if (p == num_partitions - 1)
      break;

    // Advance seed to first still-unlabeled point.
    while (min_idx < n && labels[static_cast<std::size_t>(min_idx)] != -1)
      ++min_idx;
  }

  return labels;
}
