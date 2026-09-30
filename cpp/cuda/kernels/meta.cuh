#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// K4: one-block reduction of the per-batch drift-certificate scalars.
// Replaces ~10 host .item() syncs with a single 64-byte D2H copy per batch.
struct MetaStruct {
    double load;           // 0
    double drift;          // 8
    double eta;            // 16
    double snapshot_worst; // 24
    double threshold;      // 32
    int64_t certified;     // 40
    int64_t repairs;       // 48
    int64_t n_clusters_after;  // 56
};  // 64 bytes total

// Center squared norms + their max (one block; per-dim sequential order
// matches C++ center_squared_norms). Feeds K1's distance expansion and K4.
void launch_center_norms(const float* centers, float* cnorm2, float* max_cnorm2,
                         int k, int d, cudaStream_t stream);
void launch_center_norms(const double* centers, double* cnorm2, double* max_cnorm2,
                         int k, int d, cudaStream_t stream);

// eps: 2^-52 (float64) or 2^-24 (float32) chosen by the driver.
// max_xnorm2/max_cnorm2 are device scalars produced by K1 / center_norms.
void launch_meta(const float* max_xnorm2, const float* max_cnorm2, const float* counts,
                 const int64_t* n_clusters_tensor, const float* margins,
                 const float* worst_sq, int n, int d, int k, double eps,
                 MetaStruct* meta, cudaStream_t stream);
void launch_meta(const double* max_xnorm2, const double* max_cnorm2, const double* counts,
                 const int64_t* n_clusters_tensor, const double* margins,
                 const double* worst_sq, int n, int d, int k, double eps,
                 MetaStruct* meta, cudaStream_t stream);
