#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err = (expr);                                               \
        if (err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error: ") +              \
                                     cudaGetErrorString(err));                  \
        }                                                                       \
    } while (0)

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
