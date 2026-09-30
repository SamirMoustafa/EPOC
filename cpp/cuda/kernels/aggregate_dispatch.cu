#include <cstdlib>
#include <string>

#include <torch/types.h>

#include "aggregate.cuh"
#include "aggregate_policy.cuh"

// Force the aggregate path for tests/debug via EPOC_GEMM_AGGREGATE:
// auto|0 (default), privatize|1, sort|2.
int aggregate_force_mode() {
    const char* raw = std::getenv("EPOC_GEMM_AGGREGATE");
    if (raw == nullptr) return 0;
    const std::string v(raw);
    if (v == "auto" || v == "0") return 0;
    if (v == "privatize" || v == "1") return 1;
    if (v == "sort" || v == "2") return 2;
    return 0;
}

AggregatePath choose_aggregate_path(int k, size_t element_bytes, int force) {
    if (force == 1) {
        return privatize_min_tile_fits(k, element_bytes) ? AggregatePath::Privatize
                                                         : AggregatePath::SortInverse;
    }
    if (force == 2) return AggregatePath::SortInverse;
    // Default: SortInverse. Per-dim sums accumulate in ascending-row order,
    // bit-identical to the C++ totals, so repair decisions stay deterministic
    // across backends. The privatize path remains available via the env var
    // for performance experiments.
    return AggregatePath::SortInverse;
}
