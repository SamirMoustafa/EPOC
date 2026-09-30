#include <torch/types.h>

#include "cuda_runtime_utils.cuh"
#include "two_best.cuh"

namespace {

// atomicMax lacks a float overload; distances are clamped >= 0, so their bit
// patterns order like the unsigned integers (same trick for double).
template <typename T>
struct AtomicMaxFp;
template <>
struct AtomicMaxFp<float> {
    static __device__ void apply(float* addr, float val) {
        unsigned int bits;
        memcpy(&bits, &val, sizeof(float));
        atomicMax(reinterpret_cast<unsigned int*>(addr), bits);
    }
};
template <>
struct AtomicMaxFp<double> {
    static __device__ void apply(double* addr, double val) {
        unsigned long long bits;
        memcpy(&bits, &val, sizeof(double));
        atomicMax(reinterpret_cast<unsigned long long*>(addr), bits);
    }
};

// Production (large batches): gram comes from cuBLAS; this kernel adds the
// row norms + distance expansion + two-best.
template <typename T>
__global__ void two_best_fused_kernel(const T* __restrict__ features,
                                      const T* __restrict__ gram,
                                      const T* __restrict__ cnorm2,
                                      int64_t* __restrict__ labels,
                                      T* __restrict__ margins, T* __restrict__ d0,
                                      T* __restrict__ worst_sq, T* __restrict__ max_xnorm2,
                                      int n, int d, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T* row = features + static_cast<int64_t>(i) * d;
    T xn = T(0);
    for (int dim = 0; dim < d; ++dim) xn += row[dim] * row[dim];
    AtomicMaxFp<T>::apply(max_xnorm2, xn);
    const T* grow = gram + static_cast<int64_t>(i) * k;
    T best = std::numeric_limits<T>::infinity();
    T second = std::numeric_limits<T>::infinity();
    int best_idx = 0;
    for (int c = 0; c < k; ++c) {
        T sq = xn + cnorm2[c] - static_cast<T>(2) * grow[c];
        if (sq < static_cast<T>(0)) sq = static_cast<T>(0);
        if (sq < best) {
            second = best;
            best = sq;
            best_idx = c;
        } else if (sq < second) {
            second = sq;
        }
    }
    labels[i] = best_idx;
    d0[i] = std::sqrt(best);
    margins[i] = (k >= 2) ? (std::sqrt(second) - std::sqrt(best))
                          : std::numeric_limits<T>::infinity();
    AtomicMaxFp<T>::apply(worst_sq, best);
}

template <typename T>
void launch_two_best_fused(const T* features, const T* gram, const T* cnorm2,
                           int64_t* labels, T* margins, T* d0, T* worst_sq,
                           T* max_xnorm2, int n, int d, int k, cudaStream_t stream) {
    constexpr int kThreads = 256;
    two_best_fused_kernel<T><<<ceil_div(n, kThreads), kThreads, 0, stream>>>(
        features, gram, cnorm2, labels, margins, d0, worst_sq, max_xnorm2, n, d, k);
    CUDA_CHECK(cudaGetLastError());
}

// Tiny batches: pass 1 spreads the gram dots over ~48 blocks (thread per
// (row, cluster, chunk); sequential accumulation inside the chunk), pass 2
// reduces the chunks in chunk order per (row, cluster) and runs the two-best
// scan. Avoids both the ~170us fixed cuBLAS call and the latency-bound
// single-block dot chains (f64 on GB10 is 1/64 rate).
template <typename T>
__global__ void gram_partial_kernel(const T* __restrict__ features,
                                    const T* __restrict__ centers,
                                    T* __restrict__ partials, int n, int d, int k,
                                    int nchunks) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * k * nchunks;
    if (t >= total) return;
    const int chunk = t % nchunks;
    const int c = (t / nchunks) % k;
    const int i = t / (nchunks * k);
    const int lo = chunk * d / nchunks;
    const int hi = (chunk + 1) * d / nchunks;
    const T* row = features + static_cast<int64_t>(i) * d;
    const T* center = centers + static_cast<int64_t>(c) * d;
    T g = T(0);
    for (int dim = lo; dim < hi; ++dim) g += row[dim] * center[dim];
    partials[t] = g;
}

template <typename T>
__global__ void two_best_speculate_kernel(const T* __restrict__ features,
                                          const T* __restrict__ cnorm2,
                                          const T* __restrict__ partials,
                                          int64_t* __restrict__ labels,
                                          T* __restrict__ margins, T* __restrict__ d0,
                                          T* __restrict__ worst_sq, T* __restrict__ max_xnorm2,
                                          int n, int d, int k, int nchunks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T* row = features + static_cast<int64_t>(i) * d;
    T xn = T(0);
    for (int dim = 0; dim < d; ++dim) xn += row[dim] * row[dim];
    AtomicMaxFp<T>::apply(max_xnorm2, xn);
    T best = std::numeric_limits<T>::infinity();
    T second = std::numeric_limits<T>::infinity();
    int best_idx = 0;
    for (int c = 0; c < k; ++c) {
        const T* p = partials + (static_cast<int64_t>(i) * k + c) * nchunks;
        T g = T(0);
        for (int ch = 0; ch < nchunks; ++ch) g += p[ch];  // deterministic chunk order
        T sq = xn + cnorm2[c] - static_cast<T>(2) * g;
        if (sq < static_cast<T>(0)) sq = static_cast<T>(0);
        if (sq < best) {
            second = best;
            best = sq;
            best_idx = c;
        } else if (sq < second) {
            second = sq;
        }
    }
    labels[i] = best_idx;
    d0[i] = std::sqrt(best);
    margins[i] = (k >= 2) ? (std::sqrt(second) - std::sqrt(best))
                          : std::numeric_limits<T>::infinity();
    AtomicMaxFp<T>::apply(worst_sq, best);
}

template <typename T>
void launch_two_best_speculate(const T* features, const T* centers, const T* cnorm2,
                               int64_t* labels, T* margins, T* d0, T* worst_sq,
                               T* max_xnorm2, T* partials, int nchunks, int n, int d,
                               int k, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int total = n * k * nchunks;
    gram_partial_kernel<T><<<ceil_div(total, kThreads), kThreads, 0, stream>>>(
        features, centers, partials, n, d, k, nchunks);
    two_best_speculate_kernel<T><<<ceil_div(n, kThreads), kThreads, 0, stream>>>(
        features, cnorm2, partials, labels, margins, d0, worst_sq, max_xnorm2, n, d,
        k, nchunks);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int two_best_speculate_chunks(int n, int d, int k) {
    // Enough chunks to spread ~48 blocks (one per SM on GB10-class parts).
    const int total_threads = n * k;
    int nchunks = 1;
    while (total_threads * nchunks < 48 * 256 && nchunks < d) nchunks *= 2;
    return nchunks;
}

void launch_two_best_fused(const float* features, const float* gram,
                           const float* cnorm2, int64_t* labels, float* margins,
                           float* d0, float* worst_sq, float* max_xnorm2,
                           int n, int d, int k, cudaStream_t stream) {
    launch_two_best_fused<float>(features, gram, cnorm2, labels, margins, d0, worst_sq,
                                 max_xnorm2, n, d, k, stream);
}

void launch_two_best_fused(const double* features, const double* gram,
                           const double* cnorm2, int64_t* labels, double* margins,
                           double* d0, double* worst_sq, double* max_xnorm2,
                           int n, int d, int k, cudaStream_t stream) {
    launch_two_best_fused<double>(features, gram, cnorm2, labels, margins, d0, worst_sq,
                                  max_xnorm2, n, d, k, stream);
}

void launch_two_best_speculate(const float* features, const float* centers,
                               const float* cnorm2, int64_t* labels, float* margins,
                               float* d0, float* worst_sq, float* max_xnorm2,
                               float* partials, int nchunks, int n, int d, int k,
                               cudaStream_t stream) {
    launch_two_best_speculate<float>(features, centers, cnorm2, labels, margins, d0,
                                     worst_sq, max_xnorm2, partials, nchunks, n, d, k,
                                     stream);
}

void launch_two_best_speculate(const double* features, const double* centers,
                               const double* cnorm2, int64_t* labels, double* margins,
                               double* d0, double* worst_sq, double* max_xnorm2,
                               double* partials, int nchunks, int n, int d, int k,
                               cudaStream_t stream) {
    launch_two_best_speculate<double>(features, centers, cnorm2, labels, margins, d0,
                                      worst_sq, max_xnorm2, partials, nchunks, n, d, k,
                                      stream);
}
