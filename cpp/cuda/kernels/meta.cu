#include <torch/types.h>

#include "cuda_runtime_utils.cuh"
#include "meta.cuh"

namespace {

template <typename T>
__global__ void center_norms_kernel(const T* __restrict__ centers,
                                    T* __restrict__ cnorm2, T* __restrict__ max_cnorm2,
                                    int k, int d) {
    __shared__ T s_max[256];
    T local = static_cast<T>(0);
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        T acc = T(0);
        for (int dim = 0; dim < d; ++dim) acc += centers[c * d + dim] * centers[c * d + dim];
        cnorm2[c] = acc;
        if (acc > local) local = acc;
    }
    s_max[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_max[threadIdx.x + stride] > s_max[threadIdx.x])
            s_max[threadIdx.x] = s_max[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *max_cnorm2 = s_max[0];
}

template <typename T>
void launch_center_norms(const T* centers, T* cnorm2, T* max_cnorm2, int k, int d,
                         cudaStream_t stream) {
    center_norms_kernel<T><<<1, 256, 0, stream>>>(centers, cnorm2, max_cnorm2, k, d);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
__global__ void meta_kernel(const T* __restrict__ max_xnorm2, const T* __restrict__ max_cnorm2,
                            const T* __restrict__ counts,
                            const int64_t* __restrict__ n_clusters_tensor,
                            const T* __restrict__ margins, const T* __restrict__ worst_sq,
                            int n, int d, int k, double eps, MetaStruct* __restrict__ meta) {
    __shared__ T s_min_count[256];
    __shared__ int64_t s_certified[256];

    T local = std::numeric_limits<T>::infinity();
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        if (counts[c] < local) local = counts[c];
    }
    s_min_count[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_min_count[threadIdx.x + stride] < s_min_count[threadIdx.x])
            s_min_count[threadIdx.x] = s_min_count[threadIdx.x + stride];
        __syncthreads();
    }

    const int k_active = static_cast<int>(n_clusters_tensor[0]);

    double eta = 0.0, snapshot_worst = 0.0, load = 0.0, drift = -1.0, threshold = -1.0;
    int64_t certified = 0;

    if (threadIdx.x == 0) {
        const double m2 = static_cast<double>(std::max(max_xnorm2[0], max_cnorm2[0]));
        eta = std::sqrt(8.0 * static_cast<double>(d + 4) * eps * m2);
        snapshot_worst = static_cast<double>(std::sqrt(worst_sq[0])) + eta;
        const double min_count = static_cast<double>(s_min_count[0]);
        load = std::log1p(static_cast<double>(n) / min_count);
        if (load < 1.0) {
            drift = snapshot_worst * load / (1.0 - load);
            threshold = 2.0 * drift * (1.0 + 1e-9) + 4.0 * eta;
        }
        if (k_active == 1) {
            certified = n;  // one cluster => one possible label
        }
        meta->load = load;
        meta->drift = drift;
        meta->eta = eta;
        meta->snapshot_worst = snapshot_worst;
        meta->threshold = threshold;
        meta->repairs = 0;
        meta->n_clusters_after = k_active;
    }
    __syncthreads();

    __shared__ double s_threshold;
    __shared__ int s_k_active;
    __shared__ int s_certify;

    if (threadIdx.x == 0) {
        s_threshold = threshold;
        s_k_active = k_active;
        s_certify = (k_active >= 2 && drift >= 0.0) ? 1 : 0;
        meta->certified = certified;
    }
    __syncthreads();

    if (s_certify) {
        int64_t cnt = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (static_cast<double>(margins[i]) > s_threshold) ++cnt;
        }
        s_certified[threadIdx.x] = cnt;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_certified[threadIdx.x] += s_certified[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) meta->certified = s_certified[0];
    }
}

template <typename T>
void launch_meta(const T* max_xnorm2, const T* max_cnorm2, const T* counts,
                 const int64_t* n_clusters_tensor, const T* margins, const T* worst_sq,
                 int n, int d, int k, double eps, MetaStruct* meta, cudaStream_t stream) {
    meta_kernel<T><<<1, 256, 0, stream>>>(max_xnorm2, max_cnorm2, counts, n_clusters_tensor,
                                          margins, worst_sq, n, d, k, eps, meta);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_center_norms(const float* centers, float* cnorm2, float* max_cnorm2,
                         int k, int d, cudaStream_t stream) {
    launch_center_norms<float>(centers, cnorm2, max_cnorm2, k, d, stream);
}

void launch_center_norms(const double* centers, double* cnorm2, double* max_cnorm2,
                         int k, int d, cudaStream_t stream) {
    launch_center_norms<double>(centers, cnorm2, max_cnorm2, k, d, stream);
}

void launch_meta(const float* max_xnorm2, const float* max_cnorm2, const float* counts,
                 const int64_t* n_clusters_tensor, const float* margins,
                 const float* worst_sq, int n, int d, int k, double eps,
                 MetaStruct* meta, cudaStream_t stream) {
    launch_meta<float>(max_xnorm2, max_cnorm2, counts, n_clusters_tensor, margins, worst_sq,
                       n, d, k, eps, meta, stream);
}

void launch_meta(const double* max_xnorm2, const double* max_cnorm2, const double* counts,
                 const int64_t* n_clusters_tensor, const double* margins,
                 const double* worst_sq, int n, int d, int k, double eps,
                 MetaStruct* meta, cudaStream_t stream) {
    launch_meta<double>(max_xnorm2, max_cnorm2, counts, n_clusters_tensor, margins, worst_sq,
                        n, d, k, eps, meta, stream);
}
