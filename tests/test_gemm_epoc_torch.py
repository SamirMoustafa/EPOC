"""GemmEPOC (torch GEMM-EPOC front-end) parity and behavior tests.

One float64 CPU parity check against the C++ gemm_epoc engine, one behavior
check (empty batch, strict-> birth boundary), and one native-CUDA parity
check that skips cleanly without a GPU or the optional extension.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from parallel_online_minibatch_dp_means.gemm_epoc_cuda_extension import cuda_extension_available
from parallel_online_minibatch_dp_means.gemm_epoc_torch import GemmEPOC
from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans

SEED = 42


def _min_sq_distances(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    diff = features[:, np.newaxis, :] - centers[np.newaxis, :, :]
    return np.min(np.sum(diff * diff, axis=2), axis=1)


def _sort_centers(centers: np.ndarray) -> np.ndarray:
    if len(centers) == 0:
        return centers
    return centers[np.lexsort(centers.T[::-1])]


def _assert_centers_equivalent(features: np.ndarray, actual, expected, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    assert actual_arr.shape == expected_arr.shape
    np.testing.assert_allclose(_min_sq_distances(features, actual_arr), _min_sq_distances(features, expected_arr), rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sort_centers(actual_arr), _sort_centers(expected_arr), rtol=rtol, atol=atol)


def test_cpu_parity_with_cpp() -> None:
    """float64 CPU PyTorch path vs the C++ gemm_epoc engine (centers 1e-10,
    predict labels exact, repairs identical)."""
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(200, 8))
    batches = [features[i : i + 50] for i in range(0, len(features), 50)]
    lambda_ = 1.0

    cpp = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=512, random_state=SEED, _start_index=0, variant="gemm_epoc")
    model = GemmEPOC(lambda_=lambda_, maximum_centroids=512, random_state=SEED, _start_index=0, use_native=False)
    for batch in batches:
        cpp.partial_fit(batch)
        model.partial_fit(torch.as_tensor(batch, dtype=torch.float64))

    _assert_centers_equivalent(features, model.cluster_centers_.numpy(), cpp.cluster_centers_, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(model.predict(torch.as_tensor(features, dtype=torch.float64)).numpy(), cpp.predict(features))
    assert model.repair_history_ == list(cpp.repair_history_)


def test_empty_batch_noop_and_lambda_boundary() -> None:
    """Empty batches are no-ops; birth is strict > lambda (equal does not
    birth, slightly above does)."""
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(40, 8))
    model = GemmEPOC(lambda_=1.0, maximum_centroids=64, random_state=SEED, _start_index=0, use_native=False)

    model.partial_fit(torch.as_tensor(features[:0], dtype=torch.float64))  # before fit: no-op
    assert model.cluster_centers_ is None
    assert model.n_clusters == 0

    model.partial_fit(torch.as_tensor(features, dtype=torch.float64))
    centers = model.cluster_centers_.clone()
    n_before = model.n_clusters
    model.partial_fit(torch.as_tensor(features[:0], dtype=torch.float64))  # mid-fit: no-op
    assert model.n_clusters == n_before
    np.testing.assert_array_equal(model.cluster_centers_.numpy(), centers.numpy())
    assert len(model.repair_history_) == 1  # empty batch records no history

    # 1-D boundary: worst squared distance == lambda -> no birth; above -> birth.
    no_birth = GemmEPOC(lambda_=1.0, maximum_centroids=8, _start_index=0, use_native=False)
    no_birth.partial_fit(torch.as_tensor([[0.0], [1.5]], dtype=torch.float64))
    assert no_birth.n_clusters == 1

    birth = GemmEPOC(lambda_=1.0, maximum_centroids=8, _start_index=0, use_native=False)
    birth.partial_fit(torch.as_tensor([[0.0], [1.501]], dtype=torch.float64))
    assert birth.n_clusters == 2


@pytest.mark.skipif(not (torch.cuda.is_available() and cuda_extension_available()), reason="native CUDA extension or GPU unavailable")
def test_native_cuda_matches_cpu() -> None:
    """Native CUDA path vs the CPU PyTorch path on the same float64 batches."""
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(200, 8))
    batches = [features[i : i + 50] for i in range(0, len(features), 50)]
    lambda_ = 1.0

    cpu = GemmEPOC(lambda_=lambda_, maximum_centroids=512, random_state=SEED, _start_index=0, use_native=False)
    gpu = GemmEPOC(lambda_=lambda_, maximum_centroids=512, random_state=SEED, _start_index=0, use_native=True)
    for batch in batches:
        cpu.partial_fit(torch.as_tensor(batch, dtype=torch.float64))
        gpu.partial_fit(torch.as_tensor(batch, dtype=torch.float64, device="cuda"))

    _assert_centers_equivalent(features, gpu.cluster_centers_.cpu().numpy(), cpu.cluster_centers_.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(gpu.predict(torch.as_tensor(features, dtype=torch.float64, device="cuda")).cpu().numpy(), cpu.predict(torch.as_tensor(features, dtype=torch.float64)).numpy())
