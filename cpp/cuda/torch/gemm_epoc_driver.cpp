// Host orchestration of one GEMM-EPOC mini-batch step (mirrors
// cpp/gemm_epoc_solver.cpp partial_fit, lines 56-174).
//
// Phase 2: implemented entirely with ATen ops — same math as the PyTorch
// path, correct but not faster. Phase 3 swaps the hot steps (two-best,
// aggregate, repair, meta, birth) for native kernels; this file keeps the
// step ORDER and the dispatch structure.
//
// Sync budget here is intentionally loose (one .item() per host decision);
// the Phase 3 meta kernel folds them into two D2H copies per batch.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "solver_cuda.h"
#include "tensor_checks.cuh"
#include "aggregate.cuh"
#include "aggregate_policy.cuh"
#include "birth.cuh"
#include "commit.cuh"
#include "meta.cuh"
#include "repair.cuh"
#include "two_best.cuh"

namespace {

// Lemma 4.5 eps: float64 uses 2^-52 (= std::numeric_limits<double>::epsilon());
// float32 uses 2^-24 as a conservative extension of the fp64-only proof.
double eps_for(const torch::Tensor& t) {
    return t.scalar_type() == torch::kFloat64 ? 2.2204460492503131e-16 : 5.9604644775390625e-08;
}

}  // namespace

std::tuple<double, double, double, int64_t, int64_t, int64_t> partial_fit_batch_cuda(
    torch::Tensor features, torch::Tensor centers, torch::Tensor counts,
    torch::Tensor n_clusters_tensor, int64_t n_clusters, double lambda,
    int64_t maximum_centroids) {
    check_cuda_float_matrix(features, "features");
    TORCH_CHECK(centers.is_cuda() && centers.dim() == 2 && centers.is_contiguous(),
                "centers must be a contiguous CUDA 2-D tensor");
    TORCH_CHECK(centers.dtype() == features.dtype(), "centers dtype must match features");
    TORCH_CHECK(counts.is_cuda() && counts.dim() == 1 && counts.is_contiguous(),
                "counts must be a contiguous CUDA 1-D tensor");
    TORCH_CHECK(counts.dtype() == features.dtype(), "counts dtype must match features");
    TORCH_CHECK(n_clusters_tensor.is_cuda() && n_clusters_tensor.dtype() == torch::kInt64 &&
                    n_clusters_tensor.numel() == 1,
                "n_clusters_tensor must be an int64 CUDA scalar");
    TORCH_CHECK(centers.size(0) == maximum_centroids, "centers must be preallocated to maximum_centroids rows");
    TORCH_CHECK(counts.size(0) == maximum_centroids, "counts must be preallocated to maximum_centroids");
    TORCH_CHECK(n_clusters >= 1 && n_clusters <= maximum_centroids, "active n_clusters out of range");

    const int64_t n = features.size(0);
    TORCH_CHECK(n > 0, "partial_fit_batch requires a non-empty batch (Python guards n==0)");
    const int64_t d = features.size(1);
    const auto opts = features.options();
    const int64_t k = n_clusters;

    auto centers_active = centers.narrow(0, 0, k);
    auto counts_active = counts.narrow(0, 0, k);

    auto cnorm2 = torch::empty({k}, opts);
    auto max_cnorm2_t = torch::zeros({1}, opts);
    if (features.scalar_type() == torch::kFloat64) {
        launch_center_norms(centers_active.data_ptr<double>(), cnorm2.data_ptr<double>(),
                            max_cnorm2_t.data_ptr<double>(), static_cast<int>(k),
                            static_cast<int>(d), at::cuda::getCurrentCUDAStream());
    } else {
        launch_center_norms(centers_active.data_ptr<float>(), cnorm2.data_ptr<float>(),
                            max_cnorm2_t.data_ptr<float>(), static_cast<int>(k),
                            static_cast<int>(d), at::cuda::getCurrentCUDAStream());
    }

    auto labels = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
    auto margins = torch::empty({n}, opts);
    auto d0 = torch::empty({n}, opts);
    auto worst_sq_t = torch::zeros({1}, opts);
    auto max_xnorm2_t = torch::zeros({1}, opts);

    // Round 0 speculation. Below the size threshold the whole expansion
    // (gram = X C^T included) is fused into K1 — the fixed ~170us cuBLAS
    // call dominates the batch=97 regime. Above it, one ATen mm (cuBLAS).
    constexpr int64_t kGramFuseMacs = 1 << 20;  // n*k*d threshold
    // gs[] in the speculate kernel holds k accumulators (max 16); fall back
    // to cuBLAS beyond that.
    const bool fuse_gram = n * k * d < kGramFuseMacs && k <= 16;
    torch::Tensor gram;
    if (!fuse_gram) {
        gram = at::mm(features, centers_active.t());
    }
    if (features.scalar_type() == torch::kFloat64) {
        if (fuse_gram) {
            const int nchunks = two_best_speculate_chunks(static_cast<int>(n),
                                                          static_cast<int>(d),
                                                          static_cast<int>(k));
            auto partials = torch::empty({n * k * nchunks}, opts);
            launch_two_best_speculate(features.data_ptr<double>(),
                                      centers_active.data_ptr<double>(),
                                      cnorm2.data_ptr<double>(), labels.data_ptr<int64_t>(),
                                      margins.data_ptr<double>(), d0.data_ptr<double>(),
                                      worst_sq_t.data_ptr<double>(), max_xnorm2_t.data_ptr<double>(),
                                      partials.data_ptr<double>(), nchunks,
                                      static_cast<int>(n), static_cast<int>(d), static_cast<int>(k),
                                      at::cuda::getCurrentCUDAStream());
        } else {
            launch_two_best_fused(features.data_ptr<double>(), gram.data_ptr<double>(),
                                  cnorm2.data_ptr<double>(), labels.data_ptr<int64_t>(),
                                  margins.data_ptr<double>(), d0.data_ptr<double>(),
                                  worst_sq_t.data_ptr<double>(), max_xnorm2_t.data_ptr<double>(),
                                  static_cast<int>(n), static_cast<int>(d), static_cast<int>(k),
                                  at::cuda::getCurrentCUDAStream());
        }
    } else {
        if (fuse_gram) {
            const int nchunks = two_best_speculate_chunks(static_cast<int>(n),
                                                          static_cast<int>(d),
                                                          static_cast<int>(k));
            auto partials = torch::empty({n * k * nchunks}, opts);
            launch_two_best_speculate(features.data_ptr<float>(),
                                      centers_active.data_ptr<float>(),
                                      cnorm2.data_ptr<float>(), labels.data_ptr<int64_t>(),
                                      margins.data_ptr<float>(), d0.data_ptr<float>(),
                                      worst_sq_t.data_ptr<float>(), max_xnorm2_t.data_ptr<float>(),
                                      partials.data_ptr<float>(), nchunks,
                                      static_cast<int>(n), static_cast<int>(d), static_cast<int>(k),
                                      at::cuda::getCurrentCUDAStream());
        } else {
            launch_two_best_fused(features.data_ptr<float>(), gram.data_ptr<float>(),
                                  cnorm2.data_ptr<float>(), labels.data_ptr<int64_t>(),
                                  margins.data_ptr<float>(), d0.data_ptr<float>(),
                                  worst_sq_t.data_ptr<float>(), max_xnorm2_t.data_ptr<float>(),
                                  static_cast<int>(n), static_cast<int>(d), static_cast<int>(k),
                                  at::cuda::getCurrentCUDAStream());
        }
    }
    // K4 meta: one block reduces eta/D0/load/drift/threshold/certified into a
    // 64-byte struct; a single D2H copy replaces ~8 scalar syncs per batch.
    auto meta_buf = torch::zeros({64}, torch::dtype(torch::kUInt8).device(features.device()));
    MetaStruct* meta_dev = reinterpret_cast<MetaStruct*>(meta_buf.data_ptr());
    const double eps = eps_for(features);
    if (features.scalar_type() == torch::kFloat64) {
        launch_meta(max_xnorm2_t.data_ptr<double>(), max_cnorm2_t.data_ptr<double>(),
                    counts_active.data_ptr<double>(), n_clusters_tensor.data_ptr<int64_t>(),
                    margins.data_ptr<double>(), worst_sq_t.data_ptr<double>(),
                    static_cast<int>(n), static_cast<int>(d), static_cast<int>(k), eps,
                    meta_dev, at::cuda::getCurrentCUDAStream());
    } else {
        launch_meta(max_xnorm2_t.data_ptr<float>(), max_cnorm2_t.data_ptr<float>(),
                    counts_active.data_ptr<float>(), n_clusters_tensor.data_ptr<int64_t>(),
                    margins.data_ptr<float>(), worst_sq_t.data_ptr<float>(),
                    static_cast<int>(n), static_cast<int>(d), static_cast<int>(k), eps,
                    meta_dev, at::cuda::getCurrentCUDAStream());
    }
    auto meta_cpu = meta_buf.cpu();  // sync point 1
    const MetaStruct* meta_h = reinterpret_cast<const MetaStruct*>(meta_cpu.data_ptr());
    const double load = meta_h->load;
    const double drift = meta_h->drift;    // < 0 marks "no bound" (L >= 1)
    const double eta = meta_h->eta;
    const double snapshot_worst = meta_h->snapshot_worst;  // D0 includes eta
    // Drift certificate (Corollary 4.2), eta-inflated per Corollary 4.6; a
    // missing bound verifies every row (threshold +inf).
    const double certify_threshold =
        (drift >= 0.0) ? meta_h->threshold : std::numeric_limits<double>::infinity();
    const int64_t certified = meta_h->certified;
    const bool need_repair = (k >= 2 && certified < n);

    // K2 aggregate: per-cluster sums of the initial labels (Corollary 1.1
    // totals). Privatize by default; sort when forced via EPOC_GEMM_AGGREGATE
    // or the privatize tile does not fit. The repair step adjusts sums in
    // place on relabel (C++ _remove/_insert_member_lazy).
    auto sums = torch::zeros({k, d}, opts);
    const size_t eb = features.element_size();
    const int force = aggregate_force_mode();
    AggregatePath path;
    if (force == 0 && need_repair) {
        path = AggregatePath::SortInverse;
    } else {
        path = choose_aggregate_path(static_cast<int>(k), eb, force);
    }
    torch::Tensor member_rows, offsets;
    if (path == AggregatePath::Privatize) {
        const size_t ws_bytes = privatize_workspace_bytes(static_cast<int>(n),
                                                          static_cast<int>(d),
                                                          static_cast<int>(k), eb);
        auto workspace = torch::empty({static_cast<int64_t>(ws_bytes)},
                                      torch::dtype(torch::kUInt8).device(features.device()));
        if (features.scalar_type() == torch::kFloat64) {
            aggregate_privatize(features.data_ptr<double>(), labels.data_ptr<int64_t>(),
                                sums.data_ptr<double>(), workspace.data_ptr(), ws_bytes,
                                static_cast<int>(n), static_cast<int>(d),
                                static_cast<int>(k), at::cuda::getCurrentCUDAStream());
        } else {
            aggregate_privatize(features.data_ptr<float>(), labels.data_ptr<int64_t>(),
                                sums.data_ptr<float>(), workspace.data_ptr(), ws_bytes,
                                static_cast<int>(n), static_cast<int>(d),
                                static_cast<int>(k), at::cuda::getCurrentCUDAStream());
        }
    } else {
        TORCH_CHECK(n < (int64_t{1} << 40), "batch too large for the sort path (n >= 2^40)");
        auto key_scratch = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
        auto val_scratch = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
        member_rows = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
        offsets = torch::empty({k + 1}, torch::dtype(torch::kInt64).device(features.device()));
        const size_t temp_bytes =
            sort_workspace_bytes(static_cast<int>(n), static_cast<int>(k)) -
            2 * static_cast<size_t>(n) * sizeof(int64_t);
        auto cub_temp = torch::empty({static_cast<int64_t>(temp_bytes)},
                                     torch::dtype(torch::kUInt8).device(features.device()));
        if (features.scalar_type() == torch::kFloat64) {
            aggregate_sort_inverse(features.data_ptr<double>(), labels.data_ptr<int64_t>(),
                                   sums.data_ptr<double>(), member_rows.data_ptr<int64_t>(),
                                   offsets.data_ptr<int64_t>(), key_scratch.data_ptr<int64_t>(),
                                   val_scratch.data_ptr<int64_t>(), cub_temp.data_ptr(),
                                   temp_bytes, static_cast<int>(n), static_cast<int>(d),
                                   static_cast<int>(k), at::cuda::getCurrentCUDAStream());
        } else {
            aggregate_sort_inverse(features.data_ptr<float>(), labels.data_ptr<int64_t>(),
                                   sums.data_ptr<float>(), member_rows.data_ptr<int64_t>(),
                                   offsets.data_ptr<int64_t>(), key_scratch.data_ptr<int64_t>(),
                                   val_scratch.data_ptr<int64_t>(), cub_temp.data_ptr(),
                                   temp_bytes, static_cast<int>(n), static_cast<int>(d),
                                   static_cast<int>(k), at::cuda::getCurrentCUDAStream());
        }
    }

    // K3 repair: single-block sequential pass over uncertified rows
    // ascending (earliest-mismatch order; C++ lines 136-157). Prefix-center
    // arithmetic is bit-identical to C++ _prefix_center_at / _verify_label_lazy;
    // sums end as the final Corollary 1.1 totals.
    if (need_repair) {
        if (path == AggregatePath::Privatize) {
            // Forced privatize with a repair: build member lists on demand.
            TORCH_CHECK(n < (int64_t{1} << 40), "batch too large for the member sort (n >= 2^40)");
            auto key_scratch = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
            auto val_scratch = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
            member_rows = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
            offsets = torch::empty({k + 1}, torch::dtype(torch::kInt64).device(features.device()));
            const size_t temp_bytes =
                sort_workspace_bytes(static_cast<int>(n), static_cast<int>(k)) -
                2 * static_cast<size_t>(n) * sizeof(int64_t);
            auto cub_temp = torch::empty({static_cast<int64_t>(temp_bytes)},
                                         torch::dtype(torch::kUInt8).device(features.device()));
            member_sort(labels.data_ptr<int64_t>(), member_rows.data_ptr<int64_t>(),
                        offsets.data_ptr<int64_t>(), key_scratch.data_ptr<int64_t>(),
                        val_scratch.data_ptr<int64_t>(), cub_temp.data_ptr(), temp_bytes,
                        static_cast<int>(n), static_cast<int>(k),
                        at::cuda::getCurrentCUDAStream());
        }
        auto prefix = torch::zeros({k, d}, opts);
        if (features.scalar_type() == torch::kFloat64) {
            launch_repair(features.data_ptr<double>(), labels.data_ptr<int64_t>(),
                          margins.data_ptr<double>(), sums.data_ptr<double>(),
                          counts_active.data_ptr<double>(), centers_active.data_ptr<double>(),
                          member_rows.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
                          prefix.data_ptr<double>(), static_cast<int>(n),
                          static_cast<int>(d), static_cast<int>(k), certify_threshold,
                          meta_dev, at::cuda::getCurrentCUDAStream());
        } else {
            launch_repair(features.data_ptr<float>(), labels.data_ptr<int64_t>(),
                          margins.data_ptr<float>(), sums.data_ptr<float>(),
                          counts_active.data_ptr<float>(), centers_active.data_ptr<float>(),
                          member_rows.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
                          prefix.data_ptr<float>(), static_cast<int>(n),
                          static_cast<int>(d), static_cast<int>(k), certify_threshold,
                          meta_dev, at::cuda::getCurrentCUDAStream());
        }
    }

    // Commit: mu_k = (n_k * mu_k + sum_k) / (n_k + m_k), one block per cluster
    // (member counts from the final labels; bit-identical order to C++ lines
    // 160-168). Replaces bincount + masked advanced indexing.
    if (features.scalar_type() == torch::kFloat64) {
        launch_commit(labels.data_ptr<int64_t>(), centers.data_ptr<double>(),
                      counts.data_ptr<double>(), sums.data_ptr<double>(),
                      static_cast<int>(n), static_cast<int>(k), static_cast<int>(d),
                      at::cuda::getCurrentCUDAStream());
    } else {
        launch_commit(labels.data_ptr<int64_t>(), centers.data_ptr<float>(),
                      counts.data_ptr<float>(), sums.data_ptr<float>(),
                      static_cast<int>(n), static_cast<int>(k), static_cast<int>(d),
                      at::cuda::getCurrentCUDAStream());
    }

    // Delayed creation, drift-pruned (SS4.5), eta-widened (SS4.6). Candidate
    // compaction runs in a kernel (no at::nonzero sync); the merged
    // worst+birth kernel reads the candidate count device-side.
    torch::Tensor cand_idx, cand_count, cand_sq;
    if (k < maximum_centroids) {
        cand_idx = torch::empty({n}, torch::dtype(torch::kInt64).device(features.device()));
        cand_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(features.device()));
        int use_all = 0;
        double cutoff = 0.0;
        if (drift >= 0.0) {
            const double delta = drift * (1.0 + 1e-9);
            const double upper = snapshot_worst + delta;
            if (upper * upper <= lambda) {
                cutoff = std::numeric_limits<double>::infinity();  // no point can exceed lambda
            } else {
                cutoff = snapshot_worst - 2.0 * delta - 3.0 * eta;
            }
        } else {
            use_all = 1;
        }
        if (features.scalar_type() == torch::kFloat64) {
            launch_compact_candidates(d0.data_ptr<double>(), cand_idx.data_ptr<int64_t>(),
                                      cand_count.data_ptr<int64_t>(), static_cast<int>(n),
                                      cutoff, use_all, at::cuda::getCurrentCUDAStream());
        } else {
            launch_compact_candidates(d0.data_ptr<float>(), cand_idx.data_ptr<int64_t>(),
                                      cand_count.data_ptr<int64_t>(), static_cast<int>(n),
                                      static_cast<float>(cutoff), use_all,
                                      at::cuda::getCurrentCUDAStream());
        }
    }
    if (k < maximum_centroids) {
        cand_sq = torch::empty({n}, opts);
        if (features.scalar_type() == torch::kFloat64) {
            launch_candidate_scan(features.data_ptr<double>(),
                                  centers_active.data_ptr<double>(),
                                  cand_idx.data_ptr<int64_t>(), cand_count.data_ptr<int64_t>(),
                                  static_cast<int>(k), static_cast<int>(d),
                                  cand_sq.data_ptr<double>(),
                                  at::cuda::getCurrentCUDAStream());
            launch_worst_and_birth(cand_sq.data_ptr<double>(), cand_idx.data_ptr<int64_t>(),
                                   cand_count.data_ptr<int64_t>(),
                                   features.data_ptr<double>(), centers.data_ptr<double>(),
                                   counts.data_ptr<double>(), k, static_cast<int>(d),
                                   maximum_centroids, lambda,
                                   n_clusters_tensor.data_ptr<int64_t>(), meta_dev,
                                   at::cuda::getCurrentCUDAStream());
        } else {
            launch_candidate_scan(features.data_ptr<float>(),
                                  centers_active.data_ptr<float>(),
                                  cand_idx.data_ptr<int64_t>(), cand_count.data_ptr<int64_t>(),
                                  static_cast<int>(k), static_cast<int>(d),
                                  cand_sq.data_ptr<float>(),
                                  at::cuda::getCurrentCUDAStream());
            launch_worst_and_birth(cand_sq.data_ptr<float>(), cand_idx.data_ptr<int64_t>(),
                                   cand_count.data_ptr<int64_t>(),
                                   features.data_ptr<float>(), centers.data_ptr<float>(),
                                   counts.data_ptr<float>(), k, static_cast<int>(d),
                                   maximum_centroids, lambda,
                                   n_clusters_tensor.data_ptr<int64_t>(), meta_dev,
                                   at::cuda::getCurrentCUDAStream());
        }
    }
    // Sync point 2: final meta read (repairs + n_clusters_after, stream-ordered
    // after the birth kernels).
    auto meta_cpu2 = meta_buf.cpu();
    const MetaStruct* meta_h2 = reinterpret_cast<const MetaStruct*>(meta_cpu2.data_ptr());
    return {load, drift, eta, certified, meta_h2->repairs, meta_h2->n_clusters_after};
}

torch::Tensor predict_cuda(torch::Tensor features, torch::Tensor centers, int64_t n_clusters) {
    check_cuda_float_matrix(features, "features");
    TORCH_CHECK(centers.is_cuda() && centers.dim() == 2 && centers.is_contiguous(),
                "centers must be a contiguous CUDA 2-D tensor");
    TORCH_CHECK(centers.dtype() == features.dtype(), "centers dtype must match features");
    TORCH_CHECK(n_clusters >= 1 && n_clusters <= centers.size(0), "active n_clusters out of range");

    auto centers_active = centers.narrow(0, 0, n_clusters);
    auto xnorm2 = features.pow(2).sum(-1);
    auto cnorm2 = centers_active.pow(2).sum(-1);
    auto gram = at::mm(features, centers_active.t());
    auto dist2 = at::clamp_min(xnorm2.unsqueeze(1) + cnorm2.unsqueeze(0) - 2.0 * gram, 0.0);
    return std::get<1>(dist2.min(1));
}
