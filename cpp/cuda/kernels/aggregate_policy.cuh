#pragma once

#include <cstddef>

// Aggregate policy constants (adapted from the reference package; the skew
// histogram and its DtoH sync are dropped — v1 policy is min-tile-fits only).
constexpr int kAggregateThreads = 256;
constexpr int kAggregateMaxBlocks = 128;
constexpr size_t kSharedMemoryBudgetStatic = 48ull * 1024ull;
constexpr size_t kSharedMemoryBudgetDynamic = 96ull * 1024ull;
constexpr int kMinTileD = 8;

// Largest tile_d such that k*tile_d sums fit the dynamic shared budget,
// halved until it fits the static budget, floored at kMinTileD (reference
// aggregate_policy.cuh).
inline int choose_tile_d(int d, int k, size_t element_bytes) {
    const size_t full = static_cast<size_t>(k) * static_cast<size_t>(d) * element_bytes;
    if (full <= kSharedMemoryBudgetDynamic) return d;
    int tile_d = d;
    while (static_cast<size_t>(k) * static_cast<size_t>(tile_d) * element_bytes > kSharedMemoryBudgetStatic) {
        tile_d /= 2;
        if (tile_d < kMinTileD) break;
    }
    const size_t per_elem = static_cast<size_t>(k) * element_bytes;
    int clamp = static_cast<int>(kSharedMemoryBudgetStatic / per_elem) - 1;
    if (tile_d > clamp && clamp >= 1) tile_d = clamp;
    if (tile_d < 1) tile_d = 1;
    return tile_d;
}

inline int privatize_block_count(int n) {
    int blocks = (n + kAggregateThreads - 1) / kAggregateThreads;
    if (blocks > kAggregateMaxBlocks) blocks = kAggregateMaxBlocks;
    if (blocks < 1) blocks = 1;
    return blocks;
}

inline bool privatize_min_tile_fits(int k, size_t element_bytes) {
    return static_cast<size_t>(k) * static_cast<size_t>(kMinTileD) * element_bytes <=
           kSharedMemoryBudgetDynamic;
}

inline size_t privatize_workspace_bytes(int n, int d, int k, size_t element_bytes) {
    const int blocks = privatize_block_count(n);
    return static_cast<size_t>(blocks) * static_cast<size_t>(k) * static_cast<size_t>(d) *
           element_bytes;
}
