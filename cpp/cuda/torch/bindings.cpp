#include <torch/extension.h>

#include "solver_cuda.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "GEMM-EPOC portable CUDA path (native kernels + ATen orchestration)";
    m.def("partial_fit_batch", &partial_fit_batch_cuda, "One GEMM-EPOC mini-batch step on CUDA",
          py::arg("features"), py::arg("centers"), py::arg("counts"),
          py::arg("n_clusters_tensor"), py::arg("n_clusters"), py::arg("lambda_"),
          py::arg("maximum_centroids"));
    m.def("predict", &predict_cuda, "Nearest-center labels on CUDA",
          py::arg("features"), py::arg("centers"), py::arg("n_clusters"));
}
