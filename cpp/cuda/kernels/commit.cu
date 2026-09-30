#include <torch/types.h>

#include "commit.cuh"
#include "cuda_runtime_utils.cuh"

namespace {

template <typename T>
__global__ void commit_kernel(const int64_t* __restrict__ labels, T* __restrict__ centers,
                              T* __restrict__ counts, const T* __restrict__ sums,
                              int n, int k, int d) {
    const int c = blockIdx.x;
    __shared__ int64_t s_part[256];
    int64_t cnt = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (labels[i] == c) ++cnt;
    }
    s_part[threadIdx.x] = cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_part[threadIdx.x] += s_part[threadIdx.x + s];
        __syncthreads();
    }
    // One thread per dim: the per-dim division is kept (bit-identical to the
    // C++/torch commit), but the 256 serial f64 divisions of a single-thread
    // loop are ~1400 cycles each on GB10 — parallelize instead.
    if (s_part[0] > 0) {
        const T m = static_cast<T>(s_part[0]);
        const T new_c = counts[c] + m;
        for (int dim = threadIdx.x; dim < d; dim += blockDim.x) {
            centers[c * d + dim] =
                (counts[c] * centers[c * d + dim] + sums[c * d + dim]) / new_c;
        }
        if (threadIdx.x == 0) counts[c] = new_c;
    }
}

template <typename T>
void launch_commit(const int64_t* labels, T* centers, T* counts, const T* sums,
                   int n, int k, int d, cudaStream_t stream) {
    commit_kernel<T><<<k, 256, 0, stream>>>(labels, centers, counts, sums, n, k, d);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_commit(const int64_t* labels, float* centers, float* counts,
                   const float* sums, int n, int k, int d, cudaStream_t stream) {
    launch_commit<float>(labels, centers, counts, sums, n, k, d, stream);
}

void launch_commit(const int64_t* labels, double* centers, double* counts,
                   const double* sums, int n, int k, int d, cudaStream_t stream) {
    launch_commit<double>(labels, centers, counts, sums, n, k, d, stream);
}
