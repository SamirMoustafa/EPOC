#include <torch/types.h>

#include "cuda_runtime_utils.cuh"
#include "repair.cuh"

// Shared layout: [cursors k int64][consumed k int64][sq k T][scalars].
namespace {

template <typename T>
__global__ void repair_kernel(const T* __restrict__ features, int64_t* __restrict__ labels,
                              const T* __restrict__ margins, T* __restrict__ sums,
                              const T* __restrict__ counts, const T* __restrict__ centers,
                              int64_t* __restrict__ member_rows,
                              int64_t* __restrict__ offsets,
                              T* __restrict__ prefix_scratch, int n, int d, int k,
                              double threshold, MetaStruct* __restrict__ meta) {
    // Warp-synchronous repair: one warp, lane-per-cluster. Same decisions and
    // arithmetic order as the C++ loop (and the former block version), but
    // __syncwarp costs ~tens of cycles instead of the ~90k-cycle CTA-barrier
    // stall chain the 256-thread version paid per row on GB10 (6 active
    // threads waiting at each barrier).
    extern __shared__ char smem[];
    int64_t* s_cursor = reinterpret_cast<int64_t*>(smem);         // k
    int64_t* s_consumed = s_cursor + k;                           // k
    T* s_sq = reinterpret_cast<T*>(s_consumed + k);               // k
    int64_t* s_scalars = reinterpret_cast<int64_t*>(
        (reinterpret_cast<uintptr_t>(s_sq + k) + 7) & ~static_cast<uintptr_t>(7));
    // s_fi: the verified row preloaded cooperatively — the per-dim verify
    // chain would otherwise serialize one L2/DRAM load latency per dim.
    T* s_fi = reinterpret_cast<T*>(
        (reinterpret_cast<uintptr_t>(s_scalars + 8) + 7) & ~static_cast<uintptr_t>(7));

    const int lane = threadIdx.x & 31;

    // Init: cursors at segment starts; prefix state = n0 * mu0.
    for (int c = lane; c < k; c += 32) {
        s_cursor[c] = offsets[c];
        s_consumed[c] = 0;
        T* psum = prefix_scratch + static_cast<int64_t>(c) * d;
        const T* mu0 = centers + static_cast<int64_t>(c) * d;
        for (int dim = 0; dim < d; ++dim) psum[dim] = counts[c] * mu0[dim];
    }
    if (lane == 0) s_scalars[0] = 0;  // scan position
    __syncwarp();

    while (true) {
        // Find the next uncertified row (margins[i] <= threshold), ascending.
        int64_t i = -1;
        if (lane == 0) {
            int64_t next = s_scalars[0];
            while (next < n) {
                if (static_cast<double>(margins[next]) <= threshold) {
                    i = next;
                    break;
                }
                ++next;
            }
            s_scalars[0] = i >= 0 ? i + 1 : next;
            s_scalars[4] = i;
        }
        __syncwarp();
        i = s_scalars[4];
        if (i < 0) break;

        // Advance each cluster cursor past members with row < i, consuming
        // them into the running prefix sums (amortized over the whole pass).
        for (int c = lane; c < k; c += 32) {
            int64_t cur = s_cursor[c];
            const int64_t hi = offsets[c + 1];
            T* psum = prefix_scratch + static_cast<int64_t>(c) * d;
            int64_t consumed = 0;
            while (cur < hi && member_rows[cur] < i) {
                const T* row = features + member_rows[cur] * d;
                for (int dim0 = 0; dim0 < d; dim0 += 8) {
                    const int nv = (d - dim0) < 8 ? (d - dim0) : 8;
                    T v[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = (j < nv) ? row[dim0 + j] : T(0);
#pragma unroll
                    for (int j = 0; j < nv; ++j) psum[dim0 + j] += v[j];
                }
                ++cur;
                ++consumed;
            }
            s_cursor[c] = cur;
            s_consumed[c] += consumed;
        }
        __syncwarp();

        // Verify: nearest prefix center, strict <, smallest index wins ties.
        // Per-cluster distances computed in C++ dim-ascending order. The row
        // is preloaded into shared once (one latency round instead of one
        // L2/DRAM round-trip per dim of the dependent chain).
        for (int idx = lane; idx < d; idx += 32) {
            s_fi[idx] = features[i * d + idx];
        }
        __syncwarp();
        for (int c = lane; c < k; c += 32) {
            const T* psum = prefix_scratch + static_cast<int64_t>(c) * d;
            const T inv = static_cast<T>(1) / (counts[c] + static_cast<T>(s_consumed[c]));
            T sq = T(0);
            for (int dim = 0; dim < d; ++dim) {
                const T diff = psum[dim] * inv - s_fi[dim];
                sq += diff * diff;
            }
            s_sq[c] = sq;
        }
        __syncwarp();

        int64_t best_idx = 0;
        if (lane == 0) {
            T best = std::numeric_limits<T>::infinity();
            for (int c = 0; c < k; ++c) {
                if (s_sq[c] < best) {
                    best = s_sq[c];
                    best_idx = c;
                }
            }
            s_scalars[1] = best_idx;
            s_scalars[2] = (best_idx != labels[i]) ? 1 : 0;
            s_scalars[3] = (best_idx != labels[i]) ? labels[i] : -1;
        }
        __syncwarp();

        if (s_scalars[2] == 0) continue;  // verified label agrees; next row

        const int64_t old = s_scalars[3];
        const int64_t new_c = s_scalars[1];

        // Remove row i from `old` (whole flat array shifts left; see the
        // block-version history for why segments alone are not enough).
        if (lane == 0) {
            const int64_t pos_old = s_cursor[old];
            for (int64_t q = pos_old; q < n - 1; ++q) member_rows[q] = member_rows[q + 1];
        }
        __syncwarp();
        for (int c = old + 1 + lane; c <= k; c += 32) offsets[c] -= 1;
        for (int c = old + 1 + lane; c < k; c += 32) s_cursor[c] -= 1;
        __syncwarp();

        // Insert row i into `new_c` at its cursor (first member >= i).
        if (lane == 0) {
            const int64_t pos_new = s_cursor[new_c];
            for (int64_t q = n - 1; q > pos_new; --q) member_rows[q] = member_rows[q - 1];
            member_rows[pos_new] = i;
        }
        __syncwarp();
        for (int c = new_c + 1 + lane; c <= k; c += 32) offsets[c] += 1;
        for (int c = new_c + 1 + lane; c < k; c += 32) s_cursor[c] += 1;

        // Totals adjustment (C++ _remove/_insert_member_lazy).
        for (int dim = lane; dim < d; dim += 32) {
            sums[old * d + dim] -= s_fi[dim];
            sums[new_c * d + dim] += s_fi[dim];
        }
        if (lane == 0) {
            labels[i] = new_c;
            atomicAdd(reinterpret_cast<unsigned long long*>(&meta->repairs), 1ull);
        }
        __syncwarp();
    }
}

template <typename T>
void launch_repair(const T* features, int64_t* labels, const T* margins, T* sums,
                   const T* counts, const T* centers, int64_t* member_rows,
                   int64_t* offsets, T* prefix_scratch, int n, int d, int k,
                   double threshold, MetaStruct* meta, cudaStream_t stream) {
    const size_t sq_off = 2 * sizeof(int64_t) * static_cast<size_t>(k);
    const size_t scalars_off = (sq_off + sizeof(T) * static_cast<size_t>(k) + 7) & ~static_cast<size_t>(7);
    const size_t fi_off = (scalars_off + 8 * sizeof(int64_t) + 7) & ~static_cast<size_t>(7);
    const size_t shared_bytes = fi_off + sizeof(T) * static_cast<size_t>(d);
    if (shared_bytes > static_cast<size_t>(48) * 1024) {
        cudaFuncSetAttribute(repair_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_bytes));
    }
    repair_kernel<T><<<1, 32, static_cast<int>(shared_bytes), stream>>>(
        features, labels, margins, sums, counts, centers, member_rows, offsets,
        prefix_scratch, n, d, k, threshold, meta);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_repair(const float* features, int64_t* labels, const float* margins,
                   float* sums, const float* counts, const float* centers,
                   int64_t* member_rows, int64_t* offsets, float* prefix_scratch,
                   int n, int d, int k, double threshold, MetaStruct* meta,
                   cudaStream_t stream) {
    launch_repair<float>(features, labels, margins, sums, counts, centers, member_rows,
                         offsets, prefix_scratch, n, d, k, threshold, meta, stream);
}

void launch_repair(const double* features, int64_t* labels, const double* margins,
                   double* sums, const double* counts, const double* centers,
                   int64_t* member_rows, int64_t* offsets, double* prefix_scratch,
                   int n, int d, int k, double threshold, MetaStruct* meta,
                   cudaStream_t stream) {
    launch_repair<double>(features, labels, margins, sums, counts, centers, member_rows,
                          offsets, prefix_scratch, n, d, k, threshold, meta, stream);
}
