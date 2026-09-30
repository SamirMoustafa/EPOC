#include <stdexcept>

#include <torch/types.h>

#include "aggregate.cuh"
#include "aggregate_policy.cuh"
#include "cuda_runtime_utils.cuh"

namespace {

template <typename T>
__global__ void privatize_partial_kernel(const T* __restrict__ data,
                                         const int64_t* __restrict__ labels,
                                         T* __restrict__ partial_sums, int n, int d, int k,
                                         int tile_d, int dim0) {
    extern __shared__ char smem[];
    T* tile = reinterpret_cast<T*>(smem);  // k * tile_d sums
    for (int idx = threadIdx.x; idx < k * tile_d; idx += blockDim.x) tile[idx] = T(0);
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int c = static_cast<int>(labels[i]);
        const T* row = data + static_cast<int64_t>(i) * d;
        for (int dim = 0; dim < tile_d; ++dim) {
            const int gdim = dim0 + dim;
            if (gdim < d) atomicAdd(&tile[c * tile_d + dim], row[gdim]);
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < k * tile_d; idx += blockDim.x) {
        const int c = idx / tile_d;
        const int dim = idx % tile_d;
        const int gdim = dim0 + dim;
        if (gdim < d) {
            atomicAdd(&partial_sums[static_cast<int64_t>(blockIdx.x) * k * d + c * d + gdim],
                      tile[idx]);
        }
    }
}

template <typename T>
__global__ void reduce_partials_to_global(const T* __restrict__ partial_sums,
                                          T* __restrict__ sums, int block_count, int k,
                                          int d) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < k * d;
         idx += gridDim.x * blockDim.x) {
        const int c = idx / d;
        const int dim = idx % d;
        T acc = T(0);
        for (int b = 0; b < block_count; ++b) {
            acc += partial_sums[static_cast<int64_t>(b) * k * d + c * d + dim];
        }
        sums[idx] = acc;
    }
}

template <typename T>
void launch_privatize(const T* data, const int64_t* labels, T* sums, void* workspace,
                      size_t workspace_bytes, int n, int d, int k, cudaStream_t stream) {
    const size_t eb = sizeof(T);
    const int tile_d = choose_tile_d(d, k, eb);
    const int blocks = privatize_block_count(n);
    T* partial_sums = reinterpret_cast<T*>(workspace);
    const size_t needed = static_cast<size_t>(blocks) * k * d * eb;
    if (workspace_bytes < needed) {
        throw std::runtime_error("privatize workspace too small");
    }
    cudaMemsetAsync(sums, 0, static_cast<size_t>(k) * d * eb, stream);
    cudaMemsetAsync(partial_sums, 0, needed, stream);
    const int shared_bytes = static_cast<int>(k * tile_d * eb);
    if (shared_bytes > static_cast<int>(kSharedMemoryBudgetStatic)) {
        cudaFuncSetAttribute(privatize_partial_kernel<T>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    }
    for (int dim0 = 0; dim0 < d; dim0 += tile_d) {
        privatize_partial_kernel<T><<<blocks, kAggregateThreads, shared_bytes, stream>>>(
            data, labels, partial_sums, n, d, k, tile_d, dim0);
    }
    reduce_partials_to_global<T><<<ceil_div(k * d, 256), 256, 0, stream>>>(
        partial_sums, sums, blocks, k, d);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void aggregate_privatize(const float* data, const int64_t* labels, float* sums,
                         void* workspace, size_t workspace_bytes, int n, int d, int k,
                         cudaStream_t stream) {
    launch_privatize<float>(data, labels, sums, workspace, workspace_bytes, n, d, k, stream);
}

void aggregate_privatize(const double* data, const int64_t* labels, double* sums,
                         void* workspace, size_t workspace_bytes, int n, int d, int k,
                         cudaStream_t stream) {
    launch_privatize<double>(data, labels, sums, workspace, workspace_bytes, n, d, k, stream);
}
