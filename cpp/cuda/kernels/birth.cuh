#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "meta.cuh"

// Candidate compaction: grid-stride over d0, atomic counter into cand_idx.
// Compaction order is arbitrary — the merged worst+birth kernel resolves the
// C++ ascending-strict-> tie-break as "max value, smallest row among ties",
// which is exactly equivalent to first-max in ascending row order.
void launch_compact_candidates(const float* d0, int64_t* cand_idx, int64_t* count,
                               int n, float cutoff, int use_all, cudaStream_t stream);
void launch_compact_candidates(const double* d0, int64_t* cand_idx, int64_t* count,
                               int n, double cutoff, int use_all, cudaStream_t stream);

// Candidate exact-distance scan (warp per candidate): lane = cluster,
// per-lane dim-ascending accumulation bit-identical to C++ _nearest_one;
// lane 0 resolves the strict < tie-break in ascending cluster order.
// Blocks beyond count[0] self-skip.
void launch_candidate_scan(const float* data, const float* centers,
                           const int64_t* cand_idx, const int64_t* count, int k,
                           int d, float* out_sq, cudaStream_t stream);
void launch_candidate_scan(const double* data, const double* centers,
                           const int64_t* cand_idx, const int64_t* count, int k,
                           int d, double* out_sq, cudaStream_t stream);

// Merged K5: single-thread worst scan (strict >, smallest row wins ties —
// the C++ ascending-scan first-max) + birth decision: cap check, strict
// worst_sq > lambda, copy row, counts = 1, n_clusters_tensor++,
// meta->n_clusters_after.
void launch_worst_and_birth(const float* cand_sq, const int64_t* cand_idx,
                            const int64_t* count, const float* data, float* centers,
                            float* counts, int64_t k, int d,
                            int64_t maximum_centroids, double lambda,
                            int64_t* n_clusters_ptr, MetaStruct* meta,
                            cudaStream_t stream);
void launch_worst_and_birth(const double* cand_sq, const int64_t* cand_idx,
                            const int64_t* count, const double* data, double* centers,
                            double* counts, int64_t k, int d,
                            int64_t maximum_centroids, double lambda,
                            int64_t* n_clusters_ptr, MetaStruct* meta,
                            cudaStream_t stream);
