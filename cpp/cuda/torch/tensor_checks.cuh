#pragma once

#include <ATen/ATen.h>
#include <torch/types.h>

inline void check_cuda_float_matrix(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.dim() == 2, name, " must be 2-D");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat64,
                name, " must be float32 or float64");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}
