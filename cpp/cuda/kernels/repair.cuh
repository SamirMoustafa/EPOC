#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "meta.cuh"

// K3: verify / repair until fixpoint (C++ _earliest_mismatch_lazy +
// _verify_label_lazy + _remove/_insert_member_lazy). Single block — the
// earliest-mismatch order is inherently sequential by row; each repair mutates
// the member lists later rows' prefix centers depend on.
//
// Inputs: frozen counts/centers (k active), initial labels, margins, threshold
// (from meta), member rows sorted ascending per cluster + offsets.
// Mutates: labels (final labels), sums (becomes the final Corollary 1.1
// totals), member_rows/offsets (discarded after the batch), meta->repairs.
// prefix_scratch: k*d buffer, zeroed on entry.
void launch_repair(const float* features, int64_t* labels, const float* margins,
                   float* sums, const float* counts, const float* centers,
                   int64_t* member_rows, int64_t* offsets, float* prefix_scratch,
                   int n, int d, int k, double threshold, MetaStruct* meta,
                   cudaStream_t stream);
void launch_repair(const double* features, int64_t* labels, const double* margins,
                   double* sums, const double* counts, const double* centers,
                   int64_t* member_rows, int64_t* offsets, double* prefix_scratch,
                   int n, int d, int k, double threshold, MetaStruct* meta,
                   cudaStream_t stream);
