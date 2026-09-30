#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// K1: per-row two-best with exact C++ else-if semantics
// (gemm_distance.h:75-96): best = strict < with smallest-index tie-break;
// second = min over c != best_idx (ties with best allowed). Outputs labels,
// margins = sqrt(second) - sqrt(best), d0 = sqrt(best), and worst_sq =
// max best_sq via atomicMax (zeroed buffer in).
// Fused production variant: computes per-row squared norms (sequential
// per-dim, C++ row_squared_norms order) and the distance expansion
// sq = max(0, xn + cnorm2[c] - 2*gram[c]) on the fly — replaces the ATen
// xnorm2/cnorm2/dist2 kernels. Also atomicMax-reduces max_xnorm2 for K4.
void launch_two_best_fused(const float* features, const float* gram,
                           const float* cnorm2, int64_t* labels, float* margins,
                           float* d0, float* worst_sq, float* max_xnorm2,
                           int n, int d, int k, cudaStream_t stream);
void launch_two_best_fused(const double* features, const double* gram,
                           const double* cnorm2, int64_t* labels, double* margins,
                           double* d0, double* worst_sq, double* max_xnorm2,
                           int n, int d, int k, cudaStream_t stream);

// Speculation for tiny batches without cuBLAS: gram = X C^T is computed in a
// first kernel spread across ~48 blocks (thread per (row, cluster, dim chunk);
// per-thread chunks accumulate sequentially, so the chunk order is
// deterministic), then a second kernel reduces the chunks per (row, cluster)
// in chunk order and runs the two-best scan. gram_partials must have
// n * k * nchunks elements; nchunks chosen to fill the SMs.
int two_best_speculate_chunks(int n, int d, int k);
void launch_two_best_speculate(const float* features, const float* centers,
                               const float* cnorm2, int64_t* labels, float* margins,
                               float* d0, float* worst_sq, float* max_xnorm2,
                               float* gram_partials, int nchunks,
                               int n, int d, int k, cudaStream_t stream);
void launch_two_best_speculate(const double* features, const double* centers,
                               const double* cnorm2, int64_t* labels, double* margins,
                               double* d0, double* worst_sq, double* max_xnorm2,
                               double* gram_partials, int nchunks,
                               int n, int d, int k, cudaStream_t stream);
