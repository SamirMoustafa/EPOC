/**
 * GEMM-EPOC: GEMM speculation + lazy on-demand prefix verification
 * (Sections 4.5-4.7 of the paper).
 *
 * Speculate / certify / verify / repair, per batch. Relative to replaying
 * exact prefix states, it trades bit-exactness of intermediate arithmetic for
 * speed while keeping the verified-label semantics:
 *
 *   Round 0   : speculative labels against the start-of-batch snapshot, with
 *               distances via one fp64 BLAS GEMM (||x-c||^2 = ||x||^2 -
 *               2 x.c + ||c||^2, CBLAS when available; naive fallback).
 *               GEMM-rounded distances differ from the naive loop by at most
 *               eta (Lemma 4.16).
 *   Certify   : the a priori drift bound of Prop. 4.12 (Delta = D0*L/(1-L)
 *               when L = ln(1 + b/min_k n_k^0) < 1) certifies every point
 *               whose snapshot margin exceeds 2*Delta + 4*eta (Corollary
 *               4.17). Certified points skip verification: their speculated
 *               labels are provably the sequential labels.
 *   Step 2    : lazy on-demand prefix centers (Corollary 4.4) — for each
 *               uncertified point i, _prefix_center_at walks the sorted
 *               member list for each cluster up to row i; no prefix-state
 *               matrix is materialised.  O(Kd) commit via Corollary 4.3.
 *   Steps 3-4 : earliest-mismatch verification over uncertified points only,
 *               then repair of that label. Labels before the earliest
 *               mismatch already equal the sequential labels (Lemma 4.5) and
 *               each repair strictly advances it (Lemma 4.6), so the next
 *               scan resumes after the repaired position.
 *   Creation  : delayed worst-point search pruned by the drift bound
 *               (Lemma 4.14 / Corollary 4.15), with eta-widened cutoffs
 *               (Corollary 4.18) to absorb GEMM rounding in d0.
 *
 * Centers agree with the sequential trajectory up to floating-point rounding
 * (~1e-13 relative); certified labels are exactly the sequential labels
 * (Cor. 4.17), and uncertified labels are fixed by verification against
 * on-demand prefix states.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gemm_distance.h"
#include "parallel_assign.h"

namespace py = pybind11;

namespace {

class GemmEPOCEngine {
public:
  GemmEPOCEngine(double lambda, int maximum_centroids) : lambda_(lambda), maximum_centroids_(maximum_centroids) {
    if (maximum_centroids <= 0) {
      throw std::invalid_argument("maximum_centroids must be >= 1");
    }
  }

  void partial_fit(py::array_t<double> features, int start_index) {
    auto buf = features.request();
    if (buf.ndim != 2) {
      throw std::runtime_error("partial_fit: features must be 2-D (n_points, n_dims)");
    }
    const auto *data = static_cast<const double *>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);
    int d = static_cast<int>(buf.shape[1]);

    if (n == 0)
      return;

    _ensure_initialized(data, n, d, start_index);

    // Resize persistent per-batch buffers (no realloc when capacity suffices).
    labels_buf_.resize(static_cast<std::size_t>(n));
    margins_buf_.resize(static_cast<std::size_t>(n));
    d0_buf_.resize(static_cast<std::size_t>(n));

    // Round 0 — GEMM speculation against the start-of-batch snapshot,
    // yielding labels, margins, nearest snapshot distances d0_i, the worst
    // nearest squared distance, and the GEMM rounding bound eta (Lemma 4.16).
    double worst_sq = 0.0;
    double eta = 0.0;
    _speculate(data, n, labels_buf_, margins_buf_, d0_buf_, worst_sq, eta);
    // D0 conservatively includes eta so the drift bound stays valid under
    // GEMM-rounded distances (Section 4.7).
    const double snapshot_worst = std::sqrt(worst_sq) + eta;

    // A priori uniform drift bound (Prop. 4.12); drift < 0 marks "no bound".
    double drift = -1.0;
    double load = -1.0;
    {
      const double min_count = *std::min_element(counts_.begin(), counts_.end());
      load = std::log1p(static_cast<double>(n) / min_count);
      if (load < 1.0) {
        drift = snapshot_worst * load / (1.0 - load);
      }
    }
    load_history_.push_back(load);
    drift_history_.push_back(drift);
    eta_history_.push_back(eta);

    // Drift certificate (Corollary 4.13), eta-inflated per Corollary 4.17:
    // margin > 2*Delta + 4*eta guarantees the GEMM argmin equals the exact
    // snapshot argmin AND the exact margin exceeds 2*Delta.
    double certify_threshold = std::numeric_limits<double>::infinity();
    int certified = 0;
    if (k_ == 1) {
      certified = n; // one cluster => one possible label; no mismatch can exist
    } else if (drift >= 0.0) {
      certify_threshold = 2.0 * drift * (1.0 + 1e-9) + 4.0 * eta;
      for (int i = 0; i < n; ++i) {
        if (margins_buf_[static_cast<std::size_t>(i)] > certify_threshold)
          ++certified;
      }
    }

    // Resize and refill per-cluster member lists (reuse capacity).
    if (static_cast<int>(members_buf_.size()) != k_) {
      members_buf_.resize(static_cast<std::size_t>(k_));
      total_sums_buf_.assign(static_cast<std::size_t>(k_), std::vector<double>(static_cast<std::size_t>(d_), 0.0));
    }
    for (int k = 0; k < k_; ++k) {
      members_buf_[k].clear();
      total_sums_buf_[k].assign(static_cast<std::size_t>(d_), 0.0);
    }

    // Build member lists and per-cluster total sums (for the commit).
    // Corollary 4.3: μ_k^final = (n_k^0 * μ_k^0 + total_sums[k]) / (n_k^0 + m_k).
    // This replaces the full O(bd) prefix scan with O(Kd) state.
    for (int i = 0; i < n; ++i) {
      const int k = static_cast<int>(labels_buf_[i]);
      members_buf_[k].push_back(i);
      const double *pt = data + static_cast<std::size_t>(i) * d_;
      for (int dim = 0; dim < d_; ++dim) {
        total_sums_buf_[k][dim] += pt[dim];
      }
    }

    // Steps 3-4 — verify + repair until fixpoint (Lemma 4.6).
    // Skip entirely when all points are certified (Corollary 4.13(1)).
    int repairs = 0;
    if (k_ >= 2 && certified < n) {
      int frontier = 0;
      while (true) {
        int mismatch_row = -1;
        int corrected = _earliest_mismatch_lazy(data, n, labels_buf_, margins_buf_, certify_threshold, members_buf_, frontier, mismatch_row);
        if (mismatch_row < 0)
          break;

        const int previous = static_cast<int>(labels_buf_[mismatch_row]);
        labels_buf_[mismatch_row] = static_cast<std::int64_t>(corrected);

        // Update member lists and total sums (O(d) per repair).
        _remove_member_lazy(data, members_buf_[previous], total_sums_buf_[previous], mismatch_row);
        _insert_member_lazy(data, members_buf_[corrected], total_sums_buf_[corrected], mismatch_row);

        frontier = mismatch_row + 1;
        ++repairs;
      }
    }

    // Commit: apply Corollary 4.3 (O(Kd), no prefix states needed).
    for (int k = 0; k < k_; ++k) {
      const double m_k = static_cast<double>(members_buf_[k].size());
      const double n_new = counts_[k] + m_k;
      double *center = centers_.data() + static_cast<std::size_t>(k) * d_;
      for (int dim = 0; dim < d_; ++dim) {
        center[dim] = (counts_[k] * center[dim] + total_sums_buf_[k][dim]) / n_new;
      }
      counts_[k] = n_new;
    }

    _maybe_create_cluster(data, n, d0_buf_, snapshot_worst, drift, eta);

    repair_history_.push_back(repairs);
    certified_history_.push_back(static_cast<double>(certified) / static_cast<double>(n));
  }

  py::array_t<std::int64_t> predict(py::array_t<double> features) {
    auto buf = features.request();
    if (buf.ndim != 2) {
      throw std::runtime_error("predict: features must be 2-D (n_points, n_dims)");
    }
    const auto *data = static_cast<const double *>(buf.ptr);
    int n = static_cast<int>(buf.shape[0]);

    auto [labels, unused_sq, unused_row] = _compute_nearest_labels(data, n, d_);
    (void)unused_sq;
    (void)unused_row;

    auto result = py::array_t<std::int64_t>({n});
    std::copy(labels.begin(), labels.end(), result.mutable_data());
    return result;
  }

  py::object get_centers() const {
    if (!initialized_)
      return py::none();
    auto arr = py::array_t<double>({k_, d_});
    std::copy(centers_.begin(), centers_.end(), arr.mutable_data());
    return arr;
  }

  const std::vector<int> &repair_history() const { return repair_history_; }

  const std::vector<double> &certified_history() const { return certified_history_; }

  const std::vector<double> &load_history() const { return load_history_; }

  const std::vector<double> &drift_history() const { return drift_history_; }

  const std::vector<double> &eta_history() const { return eta_history_; }

private:
  void _ensure_initialized(const double *data, int n, int d, int start_index) {
    if (initialized_)
      return;
    d_ = d;
    k_ = 1;
    int idx = (start_index >= 0 && start_index < n) ? start_index : 0;
    centers_.resize(k_ * d_);
    for (int dim = 0; dim < d_; ++dim) {
      centers_[dim] = data[idx * d_ + dim];
    }
    counts_ = {1.0};
    initialized_ = true;
  }

  /** Delayed creation with drift pruning (Cor. 4.15, Lemma 4.14 / Cor. 4.15),
   * eta-widened to absorb GEMM rounding in d0 (Section 4.7):
   *   - skip the scan when K hit the cap or (D0 + Delta)^2 <= lambda
   *     (snapshot_worst already upper-bounds the exact D0 by construction);
   *   - otherwise the worst point lies among {i : d0_i >= D0 - 2*Delta - 3*eta};
   *     exact distances are recomputed there with the naive _nearest_one loop.
   * Falls back to the full scan when no drift bound is valid (drift < 0).
   */
  void _maybe_create_cluster(const double *data, int n, const std::vector<double> &d0, double snapshot_worst, double drift, double eta) {
    if (k_ >= maximum_centroids_)
      return; // creation impossible regardless of the worst distance

    int worst_row = -1;
    double worst_sq = -1.0;

    if (drift >= 0.0) {
      const double delta = drift * (1.0 + 1e-9);
      const double upper = snapshot_worst + delta;
      if (upper * upper <= lambda_)
        return; // no point can exceed lambda against post-update centers

      const double cutoff = snapshot_worst - 2.0 * delta - 3.0 * eta;
      std::vector<int> candidates;
      for (int i = 0; i < n; ++i) {
        if (d0[static_cast<std::size_t>(i)] >= cutoff)
          candidates.push_back(i);
      }
      const int n_cand = static_cast<int>(candidates.size());
#pragma omp parallel if (use_parallel(n_cand))
      {
        int local_row = -1;
        double local_sq = -1.0;
#pragma omp for schedule(static) nowait
        for (int c = 0; c < n_cand; ++c) {
          const int i = candidates[static_cast<std::size_t>(c)];
          const auto [idx, sq] = _nearest_one(data + static_cast<std::size_t>(i) * d_, d_);
          (void)idx;
          if (sq > local_sq) {
            local_sq = sq;
            local_row = i;
          }
        }
#pragma omp critical
        {
          if (local_sq > worst_sq) {
            worst_sq = local_sq;
            worst_row = local_row;
          }
        }
      }
    } else {
      auto [batch_labels, full_worst_sq, full_worst_row] = _compute_nearest_labels(data, n, d_);
      (void)batch_labels;
      worst_sq = full_worst_sq;
      worst_row = full_worst_row;
    }

    if (worst_row >= 0 && worst_sq > lambda_) {
      centers_.resize((k_ + 1) * d_);
      double *new_center = centers_.data() + k_ * d_;
      for (int dim = 0; dim < d_; ++dim) {
        new_center[dim] = data[worst_row * d_ + dim];
      }
      counts_.resize(k_ + 1);
      counts_[k_] = 1.0;
      k_++;
    }
  }

  std::pair<int, double> _nearest_one(const double *point, int d) const {
    double best = std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (int k = 0; k < k_; ++k) {
      const double *center = centers_.data() + k * d;
      double sq = 0.0;
      for (int dim = 0; dim < d; ++dim) {
        double diff = center[dim] - point[dim];
        sq += diff * diff;
      }
      if (sq < best) {
        best = sq;
        best_idx = k;
      }
    }
    return {best_idx, best};
  }

  std::tuple<std::vector<std::int64_t>, double, int> _compute_nearest_labels(const double *data, int n, int d) const {
    return parallel_label_assign(n, [&](int i) { return _nearest_one(data + i * d, d); });
  }

  /** Round 0 speculation. Fills caller-owned output buffers (no allocation).
   * When CBLAS is available, squared distances come from one BLAS GEMM via
   * ||x-c||^2 = ||x||^2 - 2 x.c + ||c||^2 (Section 4.7); otherwise the naive
   * loop is used. Sets worst_sq and eta (Lemma 4.16; eta = 0 on naive path).
   * Scratch GEMM buffers (gram_, xnorm2_, cnorm2_) are member-owned and
   * resized here; they are mutable because _speculate is logically read-only
   * from the clustering state's perspective.
   */
  void _speculate(const double *data, int n, std::vector<std::int64_t> &labels, std::vector<double> &margins, std::vector<double> &d0, double &worst_sq, double &eta) const {
    std::fill(margins.begin(), margins.end(), std::numeric_limits<double>::infinity());
    worst_sq = 0.0;
    eta = 0.0;

#ifdef HAS_CBLAS
    const std::size_t K = static_cast<std::size_t>(k_);

    xnorm2_.resize(static_cast<std::size_t>(n));
    const double max_xnorm2 = row_squared_norms(data, n, d_, xnorm2_.data());

    cnorm2_.resize(K);
    const double max_cnorm2 = center_squared_norms(centers_.data(), k_, d_, cnorm2_.data());

    gram_.resize(static_cast<std::size_t>(n) * K);
    gemm_data_centers_transposed(data, n, d_, centers_.data(), k_, gram_.data());

    eta = gemm_distance_eta(d_, max_xnorm2, max_cnorm2);

#  pragma omp parallel for if (use_parallel(n)) reduction(max : worst_sq) schedule(static)
    for (int i = 0; i < n; ++i) {
      const double *g = gram_.data() + static_cast<std::size_t>(i) * K;
      const auto argmin2 = sqdist_argmin2_from_gram_row(g, k_, xnorm2_[static_cast<std::size_t>(i)], cnorm2_.data());
      labels[static_cast<std::size_t>(i)] = argmin2.best_idx;
      const double best_dist = std::sqrt(argmin2.best_sq);
      d0[static_cast<std::size_t>(i)] = best_dist;
      if (k_ >= 2) {
        margins[static_cast<std::size_t>(i)] = std::sqrt(argmin2.second_sq) - best_dist;
      }
      worst_sq = std::max(worst_sq, argmin2.best_sq);
    }
#else
    for (int i = 0; i < n; ++i) {
      const double *point = data + static_cast<std::size_t>(i) * d_;
      double best = std::numeric_limits<double>::infinity();
      double second = std::numeric_limits<double>::infinity();
      int best_idx = 0;
      for (int k = 0; k < k_; ++k) {
        const double *center = centers_.data() + static_cast<std::size_t>(k) * d_;
        double sq = 0.0;
        for (int dim = 0; dim < d_; ++dim) {
          double diff = center[dim] - point[dim];
          sq += diff * diff;
        }
        if (sq < best) {
          second = best;
          best = sq;
          best_idx = k;
        } else if (sq < second) {
          second = sq;
        }
      }
      labels[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(best_idx);
      const double best_dist = std::sqrt(best);
      d0[static_cast<std::size_t>(i)] = best_dist;
      if (k_ >= 2) {
        margins[static_cast<std::size_t>(i)] = std::sqrt(second) - best_dist;
      }
      worst_sq = std::max(worst_sq, best);
    }
#endif
  }

  /** Compute the center of cluster k in effect just before processing row `before_row`
   * (i.e. after incorporating all members of k with row index < before_row).
   * Fills `center_out` (size d_). Called only for uncertified points (Stage 2 lazy path).
   */
  void _prefix_center_at(const double *data, int k, int before_row, double *center_out) const {
    const double n0 = counts_[k];
    const double *mu0 = centers_.data() + static_cast<std::size_t>(k) * d_;
    // Running weighted sum: start from n0 * mu_k^0.
    for (int dim = 0; dim < d_; ++dim) {
      center_out[dim] = n0 * mu0[dim];
    }
    double cnt = n0;
    for (int row : members_buf_[k]) {
      if (row >= before_row)
        break;
      const double *pt = data + static_cast<std::size_t>(row) * d_;
      for (int dim = 0; dim < d_; ++dim) {
        center_out[dim] += pt[dim];
      }
      cnt += 1.0;
    }
    const double inv = 1.0 / cnt;
    for (int dim = 0; dim < d_; ++dim) {
      center_out[dim] *= inv;
    }
  }

  /** Verify label for point at `point` (row index `row`) against prefix states.
   * Uses on-demand prefix computation (lazy, Stage 2). */
  int _verify_label_lazy(const double *data, const double *point, int row) const {
    verify_scratch_.resize(static_cast<std::size_t>(d_));
    double best = std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (int k = 0; k < k_; ++k) {
      _prefix_center_at(data, k, row, verify_scratch_.data());
      double sq = 0.0;
      for (int dim = 0; dim < d_; ++dim) {
        double diff = verify_scratch_[dim] - point[dim];
        sq += diff * diff;
      }
      if (sq < best) {
        best = sq;
        best_idx = k;
      }
    }
    return best_idx;
  }

  void _remove_member_lazy(const double *data, std::vector<int> &mem, std::vector<double> &total_sum, int row) const {
    auto it = std::lower_bound(mem.begin(), mem.end(), row);
    mem.erase(it);
    const double *pt = data + static_cast<std::size_t>(row) * d_;
    for (int dim = 0; dim < d_; ++dim) {
      total_sum[dim] -= pt[dim];
    }
  }

  void _insert_member_lazy(const double *data, std::vector<int> &mem, std::vector<double> &total_sum, int row) const {
    auto it = std::lower_bound(mem.begin(), mem.end(), row);
    mem.insert(it, row);
    const double *pt = data + static_cast<std::size_t>(row) * d_;
    for (int dim = 0; dim < d_; ++dim) {
      total_sum[dim] += pt[dim];
    }
  }

  /** Lazy earliest-mismatch scan: verifies uncertified points using on-demand
   * prefix states (Section 4.7 of the paper). */
  int _earliest_mismatch_lazy(const double *data, int n, const std::vector<std::int64_t> &labels, const std::vector<double> &margins, double certify_threshold, const std::vector<std::vector<int>> &members, int frontier, int &mismatch_row) const {
    (void)members; // uses members_buf_ indirectly via _verify_label_lazy
    mismatch_row = -1;
    int corrected = -1;

    for (int i = frontier; i < n; ++i) {
      if (margins[static_cast<std::size_t>(i)] <= certify_threshold) {
        const int verified = _verify_label_lazy(data, data + static_cast<std::size_t>(i) * d_, i);
        if (verified != static_cast<int>(labels[static_cast<std::size_t>(i)])) {
          mismatch_row = i;
          corrected = verified;
          return corrected;
        }
      }
    }
    return corrected;
  }

  double lambda_;
  int maximum_centroids_;
  bool initialized_ = false;
  int k_ = 0;
  int d_ = 0;
  std::vector<double> centers_;
  std::vector<double> counts_;
  std::vector<int> repair_history_;
  std::vector<double> certified_history_;
  std::vector<double> load_history_;
  std::vector<double> drift_history_;
  std::vector<double> eta_history_;

  // Persistent per-batch buffers — resized (not reallocated) each call.
  std::vector<std::int64_t> labels_buf_;
  std::vector<double> margins_buf_;
  std::vector<double> d0_buf_;
  std::vector<std::vector<int>> members_buf_;
  // Per-cluster total sums of assigned points (for the commit, Corollary 4.3).
  // O(Kd) memory; replaces the O(bd) prefix-state matrix of the old scan path.
  std::vector<std::vector<double>> total_sums_buf_;
  // GEMM scratch (mutable so _speculate can stay logically const).
  mutable std::vector<double> gram_;
  mutable std::vector<double> xnorm2_;
  mutable std::vector<double> cnorm2_;
  // Scratch buffer for on-demand prefix center computation in _verify_label_lazy.
  mutable std::vector<double> verify_scratch_;
};

} // namespace

namespace epoc {

void bind_gemm_epoc_solver(py::module_ &m) {
  py::class_<GemmEPOCEngine>(m, "GemmEPOCEngine")
      .def(py::init<double, int>(), py::arg("lambda_"), py::arg("maximum_centroids"))
      .def("partial_fit", &GemmEPOCEngine::partial_fit, py::arg("features"), py::arg("_start_index") = -1)
      .def("predict", &GemmEPOCEngine::predict, py::arg("features"))
      .def_property_readonly("cluster_centers_", &GemmEPOCEngine::get_centers)
      .def_property_readonly("repair_history_", &GemmEPOCEngine::repair_history)
      .def_property_readonly("certified_history_", &GemmEPOCEngine::certified_history)
      .def_property_readonly("load_history_", &GemmEPOCEngine::load_history)
      .def_property_readonly("drift_history_", &GemmEPOCEngine::drift_history)
      .def_property_readonly("eta_history_", &GemmEPOCEngine::eta_history);
}

} // namespace epoc
