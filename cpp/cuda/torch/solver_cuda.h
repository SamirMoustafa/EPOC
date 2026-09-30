#pragma once

#include <torch/extension.h>

// One GEMM-EPOC mini-batch step on CUDA (cpp/gemm_epoc_solver.cpp partial_fit).
// Returns (load, drift, eta, certified, repairs, n_clusters_after).
std::tuple<double, double, double, int64_t, int64_t, int64_t> partial_fit_batch_cuda(
    torch::Tensor features, torch::Tensor centers, torch::Tensor counts,
    torch::Tensor n_clusters_tensor, int64_t n_clusters, double lambda,
    int64_t maximum_centroids);

// Nearest-center labels (strict <, smallest index wins ties), int64.
torch::Tensor predict_cuda(torch::Tensor features, torch::Tensor centers, int64_t n_clusters);
