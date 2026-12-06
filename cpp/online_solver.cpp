/**
 * Online within-batch MiniBatch PDC-DP-Means (variant ``online``).
 *
 * Sequential assign-then-update within each batch (MacQueen 1967 lineage),
 * Dinari (2022) delayed cluster creation at batch boundaries.
 * See Section 4.1 of the paper (EPOC: Exact Parallel Online Clustering, KDD 2027).
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "parallel_assign.h"

namespace py = pybind11;

namespace {

class OnlineMiniBatchPDCDPMeans {
public:
  OnlineMiniBatchPDCDPMeans(double lambda, int maximum_centroids) : lambda_(lambda), maximum_centroids_(maximum_centroids) {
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

    for (int i = 0; i < n; ++i) {
      int label = _nearest_one(data + i * d_, d_).first;
      counts_[label] += 1.0;
      double lr = 1.0 / counts_[label];
      double *center = centers_.data() + label * d_;
      for (int dim = 0; dim < d_; ++dim) {
        center[dim] = (1.0 - lr) * center[dim] + lr * data[i * d_ + dim];
      }
    }

    _maybe_create_cluster(data, n);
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

  void _maybe_create_cluster(const double *data, int n) {
    auto [batch_labels, worst_sq, worst_row] = _compute_nearest_labels(data, n, d_);
    (void)batch_labels;

    if (worst_sq > lambda_ && k_ < maximum_centroids_) {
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

  double lambda_;
  int maximum_centroids_;
  bool initialized_ = false;
  int k_ = 0;
  int d_ = 0;
  std::vector<double> centers_;
  std::vector<double> counts_;
};

} // namespace

namespace parallel_online_minibatch_dp_means {

void bind_online_solver(py::module_ &m) {
  py::class_<OnlineMiniBatchPDCDPMeans>(m, "OnlineMiniBatchPDCDPMeans")
      .def(py::init<double, int>(), py::arg("lambda_"), py::arg("maximum_centroids"))
      .def("partial_fit", &OnlineMiniBatchPDCDPMeans::partial_fit, py::arg("features"), py::arg("_start_index") = -1)
      .def("predict", &OnlineMiniBatchPDCDPMeans::predict, py::arg("features"))
      .def_property_readonly("cluster_centers_", &OnlineMiniBatchPDCDPMeans::get_centers);
}

} // namespace parallel_online_minibatch_dp_means
