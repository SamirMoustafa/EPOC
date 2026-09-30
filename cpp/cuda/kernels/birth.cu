#include <torch/types.h>

#include "birth.cuh"
#include "cuda_runtime_utils.cuh"

namespace {

__global__ void compact_candidates_kernel(const float* __restrict__ d0,
                                          int64_t* __restrict__ cand_idx,
                                          int64_t* __restrict__ count, int n,
                                          float cutoff, int use_all) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (use_all || d0[i] >= cutoff) {
        const int64_t pos = atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ull);
        cand_idx[pos] = i;
    }
}

__global__ void compact_candidates_kernel(const double* __restrict__ d0,
                                          int64_t* __restrict__ cand_idx,
                                          int64_t* __restrict__ count, int n,
                                          double cutoff, int use_all) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (use_all || d0[i] >= cutoff) {
        const int64_t pos = atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ull);
        cand_idx[pos] = i;
    }
}

// Warp per candidate: lane = cluster; per-lane dim-ascending accumulation
// (bit-identical to _nearest_one), then lane 0 scans lanes ascending with
// strict < (smallest index wins ties). k > 32 handled in lane passes.
template <typename T>
__global__ void candidate_scan_kernel(const T* __restrict__ data,
                                      const T* __restrict__ centers,
                                      const int64_t* __restrict__ cand_idx,
                                      const int64_t* __restrict__ count,
                                      int k, int d, T* __restrict__ out_sq) {
    if (blockIdx.x >= *count) return;
    const int lane = threadIdx.x;  // 32 threads
    __shared__ T s_sq[32];
    const T* row = data + cand_idx[blockIdx.x] * d;
    T sq = std::numeric_limits<T>::infinity();
    for (int c = lane; c < k; c += 32) {
        const T* center = centers + static_cast<int64_t>(c) * d;
        T s = T(0);
        for (int dim = 0; dim < d; ++dim) {
            const T diff = center[dim] - row[dim];
            s += diff * diff;
        }
        if (s < sq) sq = s;
    }
    s_sq[lane] = sq;
    __syncwarp();
    if (lane == 0) {
        T best = std::numeric_limits<T>::infinity();
        for (int c = 0; c < k; ++c) {
            if (s_sq[c] < best) best = s_sq[c];
        }
        out_sq[blockIdx.x] = best;
    }
}

// Merged worst scan + birth. The tie rule "max value, smallest row among
// ties" reproduces C++'s ascending-scan strict > first-max exactly, so the
// nondeterministic compaction order is irrelevant.
template <typename T>
__global__ void worst_and_birth_kernel(const T* __restrict__ cand_sq,
                                       const int64_t* __restrict__ cand_idx,
                                       const int64_t* __restrict__ count,
                                       const T* __restrict__ data, T* __restrict__ centers,
                                       T* __restrict__ counts, int64_t k, int d,
                                       int64_t maximum_centroids, double lambda,
                                       int64_t* __restrict__ n_clusters_ptr,
                                       MetaStruct* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    const int64_t ncand = *count;
    T worst = T(-1);
    int64_t worst_row = -1;
    for (int64_t t = 0; t < ncand; ++t) {
        const T sq = cand_sq[t];
        if (sq > worst || (sq == worst && cand_idx[t] < worst_row)) {
            worst = sq;
            worst_row = cand_idx[t];
        }
    }
    if (worst_row < 0 || k >= maximum_centroids || !(worst > static_cast<T>(lambda))) {
        meta->n_clusters_after = k;
        return;
    }
    for (int dim = 0; dim < d; ++dim) {
        centers[k * d + dim] = data[worst_row * d + dim];
    }
    counts[k] = T(1);
    *n_clusters_ptr = k + 1;
    meta->n_clusters_after = k + 1;
}

template <typename T>
void launch_compact_candidates(const T* d0, int64_t* cand_idx, int64_t* count, int n,
                               T cutoff, int use_all, cudaStream_t stream) {
    compact_candidates_kernel<<<ceil_div(n, 256), 256, 0, stream>>>(
        d0, cand_idx, count, n, cutoff, use_all);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_candidate_scan(const T* data, const T* centers, const int64_t* cand_idx,
                           const int64_t* count, int k, int d, T* out_sq,
                           cudaStream_t stream) {
    constexpr int kBlocks = 1024;
    candidate_scan_kernel<T><<<kBlocks, 32, 0, stream>>>(
        data, centers, cand_idx, count, k, d, out_sq);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_worst_and_birth(const T* cand_sq, const int64_t* cand_idx,
                            const int64_t* count, const T* data, T* centers, T* counts,
                            int64_t k, int d, int64_t maximum_centroids, double lambda,
                            int64_t* n_clusters_ptr, MetaStruct* meta,
                            cudaStream_t stream) {
    worst_and_birth_kernel<T><<<1, 1, 0, stream>>>(
        cand_sq, cand_idx, count, data, centers, counts, k, d, maximum_centroids,
        lambda, n_clusters_ptr, meta);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace
void launch_compact_candidates(const float* d0, int64_t* cand_idx, int64_t* count,
                               int n, float cutoff, int use_all, cudaStream_t stream) {
    launch_compact_candidates<float>(d0, cand_idx, count, n, cutoff, use_all, stream);
}

void launch_compact_candidates(const double* d0, int64_t* cand_idx, int64_t* count,
                               int n, double cutoff, int use_all, cudaStream_t stream) {
    launch_compact_candidates<double>(d0, cand_idx, count, n, cutoff, use_all, stream);
}

void launch_candidate_scan(const float* data, const float* centers,
                           const int64_t* cand_idx, const int64_t* count, int k, int d,
                           float* out_sq, cudaStream_t stream) {
    launch_candidate_scan<float>(data, centers, cand_idx, count, k, d, out_sq, stream);
}

void launch_candidate_scan(const double* data, const double* centers,
                           const int64_t* cand_idx, const int64_t* count, int k, int d,
                           double* out_sq, cudaStream_t stream) {
    launch_candidate_scan<double>(data, centers, cand_idx, count, k, d, out_sq, stream);
}

void launch_worst_and_birth(const float* cand_sq, const int64_t* cand_idx,
                            const int64_t* count, const float* data, float* centers,
                            float* counts, int64_t k, int d,
                            int64_t maximum_centroids, double lambda,
                            int64_t* n_clusters_ptr, MetaStruct* meta,
                            cudaStream_t stream) {
    launch_worst_and_birth<float>(cand_sq, cand_idx, count, data, centers, counts, k, d,
                                  maximum_centroids, lambda, n_clusters_ptr, meta, stream);
}

void launch_worst_and_birth(const double* cand_sq, const int64_t* cand_idx,
                            const int64_t* count, const double* data, double* centers,
                            double* counts, int64_t k, int d,
                            int64_t maximum_centroids, double lambda,
                            int64_t* n_clusters_ptr, MetaStruct* meta,
                            cudaStream_t stream) {
    launch_worst_and_birth<double>(cand_sq, cand_idx, count, data, centers, counts, k, d,
                                   maximum_centroids, lambda, n_clusters_ptr, meta, stream);
}
