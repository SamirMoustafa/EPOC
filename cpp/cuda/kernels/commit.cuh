#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// Corollary 1.1 commit: mu_k = (n_k * mu_k + sum_k) / (n_k + m_k), one block
// per cluster. Member counts come from the final labels (deterministic,
// works for both aggregate paths); per-dim update order matches C++ lines
// 160-168 bit-for-bit.
void launch_commit(const int64_t* labels, float* centers, float* counts,
                   const float* sums, int n, int k, int d, cudaStream_t stream);
void launch_commit(const int64_t* labels, double* centers, double* counts,
                   const double* sums, int n, int k, int d, cudaStream_t stream);
