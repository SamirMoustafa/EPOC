"""Equivalence tests for MiniBatch PDC-DP-Means variants.

- ``epoc`` must match ``online`` (extension correctness).
- ``minibatch`` must match pip ``MiniBatchDPMeans`` (Dinari Algorithm 5 regression).
"""

from __future__ import annotations

import numpy as np
import pytest
from pdc_dp_means import MiniBatchDPMeans

from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans

SEED = 42
MAX_ITER = 400
PDC_MAX_CENTROIDS = 512

LAMBDAS = [0.01, 1.0, 2.0]
DIMS = [8, 16]
N_SAMPLES = [50, 100, 200]
MINIBATCH_SIZES = [20, 50, 100]


def _features(n: int, dim: int) -> np.ndarray:
    return np.random.default_rng(SEED).normal(size=(n, dim))


def _min_sq_distances(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    diff = features[:, np.newaxis, :] - centers[np.newaxis, :, :]
    return np.min(np.sum(diff * diff, axis=2), axis=1)


def _sort_centers(centers: np.ndarray) -> np.ndarray:
    if len(centers) == 0:
        return centers
    return centers[np.lexsort(centers.T[::-1])]


def _assert_centers_equivalent(features: np.ndarray, actual: np.ndarray, expected: np.ndarray, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    assert actual_arr.shape == expected_arr.shape
    np.testing.assert_allclose(_min_sq_distances(features, actual_arr), _min_sq_distances(features, expected_arr), rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sort_centers(actual_arr), _sort_centers(expected_arr), rtol=rtol, atol=atol)


def _assert_centers_identical(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("batch_size", MINIBATCH_SIZES)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("dim", DIMS)
def test_epoc_matches_online(dim: int, lambda_: float, n_samples: int, batch_size: int) -> None:
    features = _features(n_samples, dim)
    online = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="online")
    epoc = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="epoc")
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        online.partial_fit(batch)
        epoc.partial_fit(batch)
    _assert_centers_identical(online.cluster_centers_, epoc.cluster_centers_)


@pytest.mark.parametrize("batch_size", MINIBATCH_SIZES)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("dim", DIMS)
def test_gemm_epoc_matches_online(dim: int, lambda_: float, n_samples: int, batch_size: int) -> None:
    features = _features(n_samples, dim)
    online = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="online")
    relaxed = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="gemm_epoc")
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        online.partial_fit(batch)
        relaxed.partial_fit(batch)
    _assert_centers_equivalent(features, relaxed.cluster_centers_, online.cluster_centers_)


@pytest.mark.parametrize("batch_size", MINIBATCH_SIZES)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("dim", DIMS)
def test_minibatch_matches_pip_reference_codebook(dim: int, lambda_: float, n_samples: int, batch_size: int) -> None:
    features = _features(n_samples, dim)
    batches = [features[i : i + batch_size] for i in range(0, len(features), batch_size)]
    init = features[0:1]
    reference = MiniBatchDPMeans(n_clusters=1, init=init, n_init=1, max_iter=MAX_ITER, batch_size=batch_size, delta=lambda_, random_state=SEED)
    model = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="minibatch")
    for batch in batches:
        reference.partial_fit(batch)
        model.partial_fit(batch)
    _assert_centers_equivalent(features, model.cluster_centers_, reference.cluster_centers_)


def test_speculate_only_matches_epoc_when_zero_repairs() -> None:
    """High-d well-separated regime: EPOC R=0 ⇒ speculate_only == epoc == online."""
    dim, n_samples, batch_size, true_k = 64, 2000, 100, 4
    rng = np.random.default_rng(SEED)
    centers = rng.normal(scale=50.0, size=(true_k, dim))
    labels = rng.integers(true_k, size=n_samples)
    features = centers[labels] + rng.normal(size=(n_samples, dim))
    lambda_ = 8.0 * dim

    online = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=32, random_state=SEED, _start_index=0, variant="online")
    epoc = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=32, random_state=SEED, _start_index=0, variant="epoc")
    speculate = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=32, random_state=SEED, _start_index=0, variant="speculate_only")
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        online.partial_fit(batch)
        epoc.partial_fit(batch)
        speculate.partial_fit(batch)

    assert epoc.repair_history_ is not None
    assert sum(epoc.repair_history_) == 0
    assert speculate.repair_history_ is not None
    assert all(r == 0 for r in speculate.repair_history_)
    _assert_centers_identical(online.cluster_centers_, epoc.cluster_centers_)
    _assert_centers_identical(epoc.cluster_centers_, speculate.cluster_centers_)


def test_speculate_only_can_diverge_when_repairs_fire() -> None:
    """Low-d overlapping regime: when EPOC repairs > 0, speculate_only need not match online."""
    dim, n_samples, batch_size = 2, 5000, 256
    rng = np.random.default_rng(0)
    # Tightly overlapping 1-D-ish blobs in 2-D so snapshot labels often mismatch MacQueen order.
    centers = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
    labels = rng.integers(len(centers), size=n_samples)
    features = centers[labels] + rng.normal(scale=0.8, size=(n_samples, dim))
    lambda_ = 2.0

    online = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=64, random_state=0, _start_index=0, variant="online")
    epoc = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=64, random_state=0, _start_index=0, variant="epoc")
    speculate = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=64, random_state=0, _start_index=0, variant="speculate_only")
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        online.partial_fit(batch)
        epoc.partial_fit(batch)
        speculate.partial_fit(batch)

    assert epoc.repair_history_ is not None
    total_repairs = sum(epoc.repair_history_)
    assert total_repairs > 0, "expected repairs in overlapping d=2 regime"
    _assert_centers_identical(online.cluster_centers_, epoc.cluster_centers_)
    # Speculated trajectory may diverge after unrepaired mismatches.
    assert not np.array_equal(np.asarray(online.cluster_centers_), np.asarray(speculate.cluster_centers_))


def test_speculate_only_histories_length_after_fit() -> None:
    features = _features(100, 8)
    model = MiniBatchPDCDPMeans(lambda_=2.0, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="speculate_only")
    model.partial_fit(features[:30])
    model.partial_fit(features[30:60])
    model.partial_fit(features[60:])

    assert model.load_history_ is not None and len(model.load_history_) == 3
    assert model.drift_history_ is not None and len(model.drift_history_) == 3
    assert model.repair_history_ is not None and len(model.repair_history_) == 3
    assert all(r == 0 for r in model.repair_history_)
    assert model.certified_history_ is not None and len(model.certified_history_) == 3


def test_epoc_histories_length_after_fit() -> None:
    """load_history_, drift_history_, repair_history_, certified_history_
    all have one entry per processed batch."""
    features = _features(100, 8)
    epoc = MiniBatchPDCDPMeans(lambda_=2.0, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="epoc")
    epoc.partial_fit(features[:30])
    epoc.partial_fit(features[30:60])
    epoc.partial_fit(features[60:])

    assert epoc.load_history_ is not None and len(epoc.load_history_) == 3
    assert epoc.drift_history_ is not None and len(epoc.drift_history_) == 3
    assert epoc.repair_history_ is not None and len(epoc.repair_history_) == 3
    assert epoc.certified_history_ is not None and len(epoc.certified_history_) == 3


def test_gemm_epoc_histories_length_after_fit() -> None:
    """gemm_epoc records load_, drift_, eta_, repair_, certified_ per batch."""
    features = _features(100, 8)
    relaxed = MiniBatchPDCDPMeans(lambda_=2.0, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="gemm_epoc")
    relaxed.partial_fit(features[:30])
    relaxed.partial_fit(features[30:60])
    relaxed.partial_fit(features[60:])

    assert relaxed.load_history_ is not None and len(relaxed.load_history_) == 3
    assert relaxed.drift_history_ is not None and len(relaxed.drift_history_) == 3
    assert relaxed.eta_history_ is not None and len(relaxed.eta_history_) == 3
    assert relaxed.repair_history_ is not None and len(relaxed.repair_history_) == 3
    assert relaxed.certified_history_ is not None and len(relaxed.certified_history_) == 3


def test_online_histories_return_none() -> None:
    """online (non-EPOC) engines return None for history properties."""
    features = _features(50, 8)
    online = MiniBatchPDCDPMeans(lambda_=2.0, maximum_centroids=PDC_MAX_CENTROIDS, random_state=SEED, _start_index=0, variant="online")
    online.partial_fit(features)

    assert online.load_history_ is None
    assert online.drift_history_ is None
    assert online.eta_history_ is None
    assert online.repair_history_ is None
    assert online.certified_history_ is None
