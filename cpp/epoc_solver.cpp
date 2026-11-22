/**
 * EPOC (Exact Parallel Online Clustering) MiniBatch PDC-DP-Means — exact path.
 *
 * EPOC (docs/parallel-online-minibatch-extension.md SS3).
 * Standalone engine — bit-identical to the ``online`` sequential solver.
 *
 * Parallel structure per batch:
 *   Round 0   : speculative labels against snapshot centers (OpenMP over
 *               points), tracking each point's snapshot margin (second-nearest
 *               minus nearest distance) as a byproduct.
 *   Certify   : the a priori drift bound of docs SS4.2 (Delta = D0*L/(1-L)
 *               when L = ln(1 + b/min_k n_k^0) < 1) certifies every point
 *               whose margin exceeds 2*Delta; certified points are excluded
 *               from verification (Corollary 4.2 — their speculated labels
 *               are provably the sequential online labels).
 *   Step 2    : per-cluster prefix replay (OpenMP over clusters, Corollary 1.2).
 *   Steps 3-4 : earliest-mismatch verification over uncertified points only
 *               (OpenMP over points, running per-cluster cursors instead of a
 *               binary search per point); each repair then replays only the
 *               suffixes of the two clusters touched by the corrected label —
 *               positions before the earliest mismatch never change
 *               (Lemma 3.2), so no full rebuild is needed.
 *   Creation  : delayed worst-point search on post-update centers, pruned by
 *               the same drift bound (docs SS4.5): every post-update nearest
 *               distance lies within Delta of the snapshot distance d0_i from
 *               Round 0 (Lemma 4.3), so the argmax lives in the candidate set
 *               {i : d0_i >= D0 - 2*Delta} and the whole scan is skipped when
 *               (D0 + Delta)^2 <= lambda or K has hit the cap (Corollary 4.4)
 *               — same result, bit-identical centers.
 *
 * Bit-exactness with ``online`` (Remark 3.5) is preserved: prefix states are
 * replayed with the identical iterative update and identical smallest-index
 * argmin tie-breaking; cluster counts stay exact integers in doubles, so the
 * suffix replays produce the same floating-point sequence as a full replay.
 * Certified pruning never changes any label (Corollary 4.2); the drift bound
 * is inflated by (1 + 1e-9) as floating-point defense in depth.
 *
 * Instrumentation (docs SS6.2): per processed batch, the number of repairs is
 * exposed as ``repair_history_`` and the certified fraction as
 * ``certified_history_``.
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

#include "parallel_assign.h"

namespace py = pybind11;

namespace {

class EPOCMiniBatchPDCDPMeans {
public:
  EPOCMiniBatchPDCDPMeans(double lambda, int maximum_centroids, bool verify_and_repair = true) : lambda_(lambda), maximum_centroids_(maximum_centroids), verify_and_repair_(verify_and_repair) {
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

    // Round 0 — speculate against the start-of-batch snapshot (parallel over
    // points), tracking each point's snapshot margin and nearest snapshot
    // distance d0_i (for the drift certificate and creation pruning).
    auto [labels, margins, d0, worst_sq] = _speculate(data, n);
    const double snapshot_worst = std::sqrt(worst_sq); // D0 of docs SS4.2

    // A priori uniform drift bound (docs SS4.2): Delta = D0 * L / (1 - L),
    // valid when L = ln(1 + b / min_k n_k^0) < 1; drift < 0 marks "no bound".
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

    // Drift certificate (Corollary 4.2): every point whose snapshot margin
    // exceeds 2*Delta provably keeps its speculated label in the sequential
    // online run, so verification may skip it. When no bound is valid the
    // threshold stays +inf and nothing is certified — full verification runs,
    // and correctness never depends on the certificate.
    double certify_threshold = std::numeric_limits<double>::infinity();
    int certified = 0;
    if (k_ == 1) {
      certified = n; // one cluster => one possible label; no mismatch can exist
    } else if (drift >= 0.0) {
      certify_threshold = 2.0 * drift * (1.0 + 1e-9); // (1+1e-9): floating-point defense in depth
      for (int i = 0; i < n; ++i) {
        if (margins[static_cast<std::size_t>(i)] > certify_threshold)
          ++certified;
      }
    }

    std::vector<std::vector<int>> members(k_);
    std::vector<std::vector<double>> states(k_);
    std::vector<double> final_counts(k_);

    for (int i = 0; i < n; ++i) {
      members[labels[i]].push_back(i);
    }

    // Step 2 — per-cluster prefix replay, parallel over clusters (Corollary 1.2).
    _replay_all_clusters(data, n, members, states, final_counts);

    // Steps 3-4 — verify + repair until fixpoint (Lemma 3.2: frontier only
    // moves forward), skipping certified points (Corollary 4.2).
    // When verify_and_repair_ is false (speculate-only ablation), commit the
    // Round-0 labels after replay and skip verification entirely.
    int repairs = 0;
    if (verify_and_repair_ && k_ >= 2) {
      int frontier = 0;
      while (true) {
        int mismatch_row = -1;
        int corrected = _earliest_mismatch(data, n, labels, margins, certify_threshold, members, states, frontier, mismatch_row);
        if (mismatch_row < 0)
          break;

        const int previous = static_cast<int>(labels[mismatch_row]);
        labels[mismatch_row] = static_cast<std::int64_t>(corrected);

        // Incremental repair: only the two affected clusters change, and only
        // from the edited position onward (their prefixes below the mismatch
        // are untouched, so the replayed suffix is bit-identical to a rebuild).
        _remove_member(data, members[previous], states[previous], final_counts[previous], previous, mismatch_row);
        _insert_member(data, members[corrected], states[corrected], final_counts[corrected], corrected, mismatch_row);

        frontier = mismatch_row + 1;
        ++repairs;
      }
    }

    for (int k = 0; k < k_; ++k) {
      const std::size_t m_k = members[k].size();
      std::copy(states[k].begin() + m_k * d_, states[k].begin() + (m_k + 1) * d_, centers_.begin() + static_cast<std::size_t>(k) * d_);
      counts_[k] = final_counts[k];
    }

    _maybe_create_cluster(data, n, d0, snapshot_worst, drift);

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

  /** Delayed creation with drift pruning (docs SS4.5, Lemma 4.3 / Cor. 4.4).
   *
   * Every post-update center stays within Delta of its snapshot (Prop. 4.1),
   * so each point's post-update nearest distance lies in [d0_i - Delta,
   * d0_i + Delta]. Hence:
   *   (i)  if K hit the cap, or (D0 + Delta)^2 <= lambda, no creation can
   *        happen — skip the scan entirely;
   *   (ii) otherwise the worst point lies in {i : d0_i >= D0 - 2*Delta};
   *        exact distances are recomputed only there with the identical
   *        _nearest_one loop, so the created center is bit-identical to the
   *        full scan (argmax ties are measure-zero in continuous data).
   * When no drift bound is valid (drift < 0), fall back to the full scan.
   * Delta is inflated by (1+1e-9) as floating-point defense in depth.
   */
  void _maybe_create_cluster(const double *data, int n, const std::vector<double> &d0, double snapshot_worst, double drift) {
    if (k_ >= maximum_centroids_)
      return; // creation impossible regardless of the worst distance

    int worst_row = -1;
    double worst_sq = -1.0;

    if (drift >= 0.0) {
      const double delta = drift * (1.0 + 1e-9);
      const double upper = snapshot_worst + delta;
      if (upper * upper <= lambda_)
        return; // no point can exceed lambda against post-update centers

      const double cutoff = snapshot_worst - 2.0 * delta;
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

  /** Round 0 speculation that also yields the drift-certificate inputs:
   *  per-point snapshot margins (second-nearest minus nearest distance, +inf
   *  when k_ == 1) and the worst nearest squared distance (D0^2 in docs SS4.2).
   *  Best-label selection is bit-identical to _nearest_one (strict <, so the
   *  smallest index wins ties). */
  /** Round 0: labels, snapshot margins, nearest snapshot distances d0_i, and
   *  the worst nearest squared distance (D0^2). d0 feeds creation pruning
   *  (docs SS4.5); margins feed the drift certificate (Corollary 4.2). */
  std::tuple<std::vector<std::int64_t>, std::vector<double>, std::vector<double>, double> _speculate(const double *data, int n) const {
    std::vector<double> margins(static_cast<std::size_t>(n), std::numeric_limits<double>::infinity());
    std::vector<double> d0(static_cast<std::size_t>(n));
    auto [labels, worst_sq, worst_row] = parallel_label_assign(n, [&](int i) {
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
      const double best_dist = std::sqrt(best);
      d0[static_cast<std::size_t>(i)] = best_dist;
      if (k_ >= 2) {
        margins[static_cast<std::size_t>(i)] = std::sqrt(second) - best_dist;
      }
      return std::make_pair(best_idx, best);
    });
    (void)worst_row;
    return {std::move(labels), std::move(margins), std::move(d0), worst_sq};
  }

  /** Replay cluster k's prefix states from member index `from` onward.
   *
   * states[t] is the center after processing members [0, t); states[0] is the
   * start-of-batch center. Counts are exact integers stored in doubles, so
   * seeding `count` at counts_[k] + from is bit-identical to accumulating
   * from zero — suffix replays reproduce a full replay exactly.
   */
  void _replay_cluster(const double *data, const std::vector<int> &mem, std::vector<double> &st, double &final_count, int k, std::size_t from) const {
    st.resize((mem.size() + 1) * static_cast<std::size_t>(d_));
    if (from == 0) {
      std::copy(centers_.begin() + static_cast<std::size_t>(k) * d_, centers_.begin() + static_cast<std::size_t>(k + 1) * d_, st.begin());
    }

    double count = counts_[k] + static_cast<double>(from);
    for (std::size_t t = from; t < mem.size(); ++t) {
      const double *prev = st.data() + t * d_;
      double *next = st.data() + (t + 1) * d_;
      const double *point = data + static_cast<std::size_t>(mem[t]) * d_;
      count += 1.0;
      double lr = 1.0 / count;
      for (int dim = 0; dim < d_; ++dim) {
        next[dim] = (1.0 - lr) * prev[dim] + lr * point[dim];
      }
    }
    final_count = count;
  }

  /** Step 2: full prefix reconstruction, parallel over clusters (Corollary 1.2). */
  void _replay_all_clusters(const double *data, int n, const std::vector<std::vector<int>> &members, std::vector<std::vector<double>> &states, std::vector<double> &final_counts) const {
#pragma omp parallel for if (use_parallel(n) && k_ >= 2) schedule(static)
    for (int k = 0; k < k_; ++k) {
      _replay_cluster(data, members[k], states[k], final_counts[k], k, 0);
    }
  }

  void _remove_member(const double *data, std::vector<int> &mem, std::vector<double> &st, double &final_count, int k, int row) const {
    auto it = std::lower_bound(mem.begin(), mem.end(), row);
    const std::size_t pos = static_cast<std::size_t>(it - mem.begin());
    mem.erase(it);
    _replay_cluster(data, mem, st, final_count, k, pos);
  }

  void _insert_member(const double *data, std::vector<int> &mem, std::vector<double> &st, double &final_count, int k, int row) const {
    auto it = std::lower_bound(mem.begin(), mem.end(), row);
    const std::size_t pos = static_cast<std::size_t>(it - mem.begin());
    mem.insert(it, row);
    _replay_cluster(data, mem, st, final_count, k, pos);
  }

  /** Verify one row against the prefix states selected by `cursor`, where
   *  cursor[k] = |{ j in members[k] : j < row }| (maintained by the caller). */
  int _verify_label(const double *point, const std::vector<std::vector<double>> &states, const std::vector<std::size_t> &cursor) const {
    double best = std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (int k = 0; k < k_; ++k) {
      const double *center = states[k].data() + cursor[static_cast<std::size_t>(k)] * d_;
      double sq = 0.0;
      for (int dim = 0; dim < d_; ++dim) {
        double diff = center[dim] - point[dim];
        sq += diff * diff;
      }
      if (sq < best) {
        best = sq;
        best_idx = k;
      }
    }
    return best_idx;
  }

  /** Initialize per-cluster cursors at `row`: cursor[k] counts members of k
   *  with index < row (one binary search per cluster, then O(1) increments). */
  std::vector<std::size_t> _cursors_at(const std::vector<std::vector<int>> &members, int row) const {
    std::vector<std::size_t> cursor(static_cast<std::size_t>(k_));
    for (int k = 0; k < k_; ++k) {
      const auto &mem = members[k];
      cursor[static_cast<std::size_t>(k)] = static_cast<std::size_t>(std::lower_bound(mem.begin(), mem.end(), row) - mem.begin());
    }
    return cursor;
  }

  /** Step 3: earliest mismatch among uncertified rows (margin <= threshold).
   *  Certified rows are provably correct (Corollary 4.2) and are skipped;
   *  their cursors are still advanced so the prefix states stay aligned. */
  int _earliest_mismatch(const double *data, int n, const std::vector<std::int64_t> &labels, const std::vector<double> &margins, double certify_threshold, const std::vector<std::vector<int>> &members, const std::vector<std::vector<double>> &states, int frontier, int &mismatch_row) const {
    mismatch_row = -1;
    const int remaining = n - frontier;
    int corrected = -1;

#pragma omp parallel if (use_parallel(remaining))
    {
      int local_row = -1;
      int local_label = -1;
      std::vector<std::size_t> cursor;
      int cursor_row = -1; // row the cursor is positioned at (-1 = uninitialized)
#pragma omp for schedule(static)
      for (int i = frontier; i < n; ++i) {
        if (local_row >= 0)
          continue;
        if (cursor_row != i) {
          cursor = _cursors_at(members, i); // first row of this thread's chunk
        }
        if (margins[static_cast<std::size_t>(i)] <= certify_threshold) {
          const int verified = _verify_label(data + static_cast<std::size_t>(i) * d_, states, cursor);
          if (verified != static_cast<int>(labels[static_cast<std::size_t>(i)])) {
            local_row = i;
            local_label = verified;
            continue;
          }
        }
        ++cursor[static_cast<std::size_t>(labels[static_cast<std::size_t>(i)])]; // row i is a member of its own cluster
        cursor_row = i + 1;
      }
#pragma omp critical
      {
        if (local_row >= 0 && (mismatch_row < 0 || local_row < mismatch_row)) {
          mismatch_row = local_row;
          corrected = local_label;
        }
      }
    }

    return corrected;
  }

  double lambda_;
  int maximum_centroids_;
  bool verify_and_repair_ = true;
  bool initialized_ = false;
  int k_ = 0;
  int d_ = 0;
  std::vector<double> centers_;
  std::vector<double> counts_;
  std::vector<int> repair_history_;
  std::vector<double> certified_history_;
  std::vector<double> load_history_;
  std::vector<double> drift_history_;
};

} // namespace

namespace parallel_online_minibatch_dp_means {

void bind_epoc_solver(py::module_ &m) {
  py::class_<EPOCMiniBatchPDCDPMeans>(m, "EPOCMiniBatchPDCDPMeans")
      .def(py::init<double, int>(), py::arg("lambda_"), py::arg("maximum_centroids"))
      .def(py::init<double, int, bool>(), py::arg("lambda_"), py::arg("maximum_centroids"), py::arg("verify_and_repair") = true)
      .def("partial_fit", &EPOCMiniBatchPDCDPMeans::partial_fit, py::arg("features"), py::arg("_start_index") = -1)
      .def("predict", &EPOCMiniBatchPDCDPMeans::predict, py::arg("features"))
      .def_property_readonly("cluster_centers_", &EPOCMiniBatchPDCDPMeans::get_centers)
      .def_property_readonly("repair_history_", &EPOCMiniBatchPDCDPMeans::repair_history)
      .def_property_readonly("certified_history_", &EPOCMiniBatchPDCDPMeans::certified_history)
      .def_property_readonly("load_history_", &EPOCMiniBatchPDCDPMeans::load_history)
      .def_property_readonly("drift_history_", &EPOCMiniBatchPDCDPMeans::drift_history);
}

} // namespace parallel_online_minibatch_dp_means
