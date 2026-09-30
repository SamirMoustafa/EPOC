#include <algorithm>

#include <cub/cub.cuh>
#include <torch/types.h>

#include "aggregate.cuh"
#include "cuda_runtime_utils.cuh"

// Sort path: CUB SortPairs on combined keys (label << 40 | row) gives member
// lists sorted by row within each cluster, plus segment offsets. Per-dim sums
// accumulate in ascending-row order — bit-identical to the C++ totals.

namespace {

constexpr int kLabelShift = 40;  // n < 2^40 guard lives in the driver

inline int radix_end_bit(int k) {
    int bits = 0;
    int t = k - 1;
    while (t > 0) {
        ++bits;
        t >>= 1;
    }
    if (bits == 0) bits = 1;
    return std::min(64, kLabelShift + bits);
}

__global__ void fill_keys_kernel(const int64_t* __restrict__ labels,
                                 int64_t* __restrict__ keys, int64_t* __restrict__ vals,
                                 int n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = (labels[i] << kLabelShift) | i;
    vals[i] = i;
}

// One thread per cluster binary-searches the first key of each label in the
// sorted keys (lower_bound of label << 40). Empty clusters naturally get the
// next non-empty segment start; offsets[k] = n. Replaces the scan + fixup
// kernel pair.
__global__ void offsets_bsearch_kernel(const int64_t* __restrict__ sorted_keys,
                                       int64_t* __restrict__ offsets, int n, int k) {
    for (int c = threadIdx.x; c <= k; c += blockDim.x) {
        if (c == k) {
            offsets[k] = n;
            continue;
        }
        int64_t lo = 0, hi = n;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if ((sorted_keys[mid] >> kLabelShift) >= c) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        offsets[c] = lo;
    }
}

// Per-dim accumulation in ascending-row order (matches C++ total_sums loop).
template <typename T>
__global__ void segment_sums_kernel(const T* __restrict__ data,
                                    const int64_t* __restrict__ member_rows,
                                    const int64_t* __restrict__ offsets,
                                    T* __restrict__ sums, int d) {
    const int c = blockIdx.x;
    const int64_t lo = offsets[c];
    const int64_t hi = offsets[c + 1];
    for (int dim = threadIdx.x; dim < d; dim += blockDim.x) {
        T acc = T(0);
        for (int64_t p = lo; p < hi; ++p) {
            acc += data[member_rows[p] * d + dim];
        }
        sums[c * d + dim] = acc;
    }
}

size_t sort_workspace_bytes_impl(int n, int k) {
    size_t temp_bytes = 0;
    const int end_bit = radix_end_bit(k);
    cub::DeviceRadixSort::SortPairs(static_cast<void*>(nullptr), temp_bytes,
                                    static_cast<const int64_t*>(nullptr),
                                    static_cast<int64_t*>(nullptr),
                                    static_cast<const int64_t*>(nullptr),
                                    static_cast<int64_t*>(nullptr), n, 0, end_bit);
    return temp_bytes;
}

void launch_sort_pairs(const int64_t* labels, int64_t* member_rows, int64_t* offsets,
                       int64_t* key_scratch, int64_t* val_scratch, void* cub_temp,
                       size_t temp_bytes, int n, int k, cudaStream_t stream) {
    int64_t* keys = key_scratch;  // in-place sort
    fill_keys_kernel<<<ceil_div(n, 256), 256, 0, stream>>>(labels, keys, val_scratch, n);
    const int end_bit = radix_end_bit(k);
    cub::DeviceRadixSort::SortPairs(cub_temp, temp_bytes, keys, keys, val_scratch,
                                    member_rows, n, 0, end_bit, stream);
    offsets_bsearch_kernel<<<1, 256, 0, stream>>>(keys, offsets, n, k);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_sort_inverse(const T* data, const int64_t* labels, T* sums,
                         int64_t* member_rows, int64_t* offsets, int64_t* key_scratch,
                         int64_t* val_scratch, void* cub_temp, size_t temp_bytes, int n,
                         int d, int k, cudaStream_t stream) {
    launch_sort_pairs(labels, member_rows, offsets, key_scratch, val_scratch, cub_temp,
                      temp_bytes, n, k, stream);
    segment_sums_kernel<T><<<k, 256, 0, stream>>>(data, member_rows, offsets, sums, d);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

size_t sort_workspace_bytes(int n, int k) {
    return sort_workspace_bytes_impl(n, k) + 2 * static_cast<size_t>(n) * sizeof(int64_t);
}

void member_sort(const int64_t* labels, int64_t* member_rows, int64_t* offsets,
                 int64_t* key_scratch, int64_t* val_scratch, void* cub_temp,
                 size_t temp_bytes, int n, int k, cudaStream_t stream) {
    launch_sort_pairs(labels, member_rows, offsets, key_scratch, val_scratch, cub_temp,
                      temp_bytes, n, k, stream);
}

void aggregate_sort_inverse(const float* data, const int64_t* labels, float* sums,
                            int64_t* member_rows, int64_t* offsets, int64_t* key_scratch,
                            int64_t* val_scratch, void* cub_temp, size_t temp_bytes, int n,
                            int d, int k, cudaStream_t stream) {
    launch_sort_inverse<float>(data, labels, sums, member_rows, offsets, key_scratch,
                               val_scratch, cub_temp, temp_bytes, n, d, k, stream);
}

void aggregate_sort_inverse(const double* data, const int64_t* labels, double* sums,
                            int64_t* member_rows, int64_t* offsets, int64_t* key_scratch,
                            int64_t* val_scratch, void* cub_temp, size_t temp_bytes, int n,
                            int d, int k, cudaStream_t stream) {
    launch_sort_inverse<double>(data, labels, sums, member_rows, offsets, key_scratch,
                                val_scratch, cub_temp, temp_bytes, n, d, k, stream);
}
