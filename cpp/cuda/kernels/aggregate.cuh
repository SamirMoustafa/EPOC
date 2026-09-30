#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

// K2: per-cluster sums of assigned points (Corollary 1.1 totals).
// Two aggregate paths, chosen by policy or forced via EPOC_GEMM_AGGREGATE:
//   auto|0 (default), privatize|1, sort|2.
enum class AggregatePath { Privatize, SortInverse };

int aggregate_force_mode();
AggregatePath choose_aggregate_path(int k, size_t element_bytes, int force);
bool privatize_min_tile_fits(int k, size_t element_bytes);
size_t privatize_workspace_bytes(int n, int d, int k, size_t element_bytes);
size_t sort_workspace_bytes(int n, int k);

// Sums only (privatize: shared-memory tile + atomicAdd; nondeterministic
// accumulation order, within 1e-10 of the C++ ascending totals).
void aggregate_privatize(const float* data, const int64_t* labels, float* sums,
                         void* workspace, size_t workspace_bytes, int n, int d, int k,
                         cudaStream_t stream);
void aggregate_privatize(const double* data, const int64_t* labels, double* sums,
                         void* workspace, size_t workspace_bytes, int n, int d, int k,
                         cudaStream_t stream);

// Sums + repair-ready member lists: rows sorted ascending within each cluster,
// offsets[c] = first member index of cluster c, offsets[k] = n. Per-dim sums
// accumulate in ascending-row order (bit-identical to the C++ totals).
void aggregate_sort_inverse(const float* data, const int64_t* labels, float* sums,
                            int64_t* member_rows, int64_t* offsets,
                            int64_t* key_scratch, int64_t* val_scratch,
                            void* cub_temp, size_t temp_bytes, int n, int d, int k,
                            cudaStream_t stream);
void aggregate_sort_inverse(const double* data, const int64_t* labels, double* sums,
                            int64_t* member_rows, int64_t* offsets,
                            int64_t* key_scratch, int64_t* val_scratch,
                            void* cub_temp, size_t temp_bytes, int n, int d, int k,
                            cudaStream_t stream);

// Member lists only (repair prep when sums came from the privatize path).
void member_sort(const int64_t* labels, int64_t* member_rows, int64_t* offsets,
                 int64_t* key_scratch, int64_t* val_scratch, void* cub_temp,
                 size_t temp_bytes, int n, int k, cudaStream_t stream);
