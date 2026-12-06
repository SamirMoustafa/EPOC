"""Equivalence tests for EPOC.

The reference is the plain-NumPy sequential algorithm in ``sequential_reference.py``.
EPOC must reproduce its trajectory up to floating-point rounding: the same number
of centroids, and the same centroids to 1e-10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from epoc import EPOC, EPOCConfig, fit

from .sequential_reference import sequential_centers

SEED = 42
MAX_CENTROIDS = 512

LAMBDAS = [0.01, 1.0, 2.0]
DIMS = [8, 16]
N_SAMPLES = [50, 100, 200]
MINIBATCH_SIZES = [20, 50, 100]


def _features(n: int, dim: int) -> np.ndarray:
    return np.random.default_rng(SEED).normal(size=(n, dim))


def _batches(features: np.ndarray, batch_size: int) -> list[np.ndarray]:
    return [features[start : start + batch_size] for start in range(0, len(features), batch_size)]


def _fit(batches: list[np.ndarray], *, lambda_: float, maximum_centroids: int = MAX_CENTROIDS) -> EPOC:
    model = EPOC(lambda_=lambda_, maximum_centroids=maximum_centroids, random_state=SEED, _start_index=0)
    for batch in batches:
        model.partial_fit(batch)
    return model


def _assert_centers_close(actual: np.ndarray | None, expected: np.ndarray, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    assert actual is not None
    actual_arr = np.asarray(actual)
    assert actual_arr.shape == expected.shape
    np.testing.assert_allclose(actual_arr, expected, rtol=rtol, atol=atol)


def _separated_blobs(dim: int, n_samples: int, true_k: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    centers = rng.normal(scale=50.0, size=(true_k, dim))
    labels = rng.integers(true_k, size=n_samples)
    return centers[labels] + rng.normal(size=(n_samples, dim))


@pytest.mark.parametrize("batch_size", MINIBATCH_SIZES)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("dim", DIMS)
def test_matches_sequential(dim: int, lambda_: float, n_samples: int, batch_size: int) -> None:
    batches = _batches(_features(n_samples, dim), batch_size)
    model = _fit(batches, lambda_=lambda_)
    expected = sequential_centers(batches, lambda_=lambda_, maximum_centroids=MAX_CENTROIDS)
    _assert_centers_close(model.cluster_centers_, expected)


def test_respects_maximum_centroids() -> None:
    """The cap on the codebook size binds: EPOC and the reference both stop at it."""
    batches = _batches(_features(200, 8), 20)
    model = _fit(batches, lambda_=0.01, maximum_centroids=4)
    expected = sequential_centers(batches, lambda_=0.01, maximum_centroids=4)
    assert expected.shape[0] == 4
    _assert_centers_close(model.cluster_centers_, expected)


def test_matches_sequential_when_no_repair_fires() -> None:
    """High-d well-separated regime: the snapshot labels are already the sequential labels."""
    dim = 64
    lambda_ = 8.0 * dim
    batches = _batches(_separated_blobs(dim, n_samples=2000, true_k=4), 100)

    model = _fit(batches, lambda_=lambda_, maximum_centroids=32)

    assert sum(model.repair_history_) == 0
    _assert_centers_close(model.cluster_centers_, sequential_centers(batches, lambda_=lambda_, maximum_centroids=32))


def test_matches_sequential_when_repairs_fire() -> None:
    """Low-d overlapping regime: snapshot labels often differ from the sequential ones, so repairs fire."""
    dim, n_samples, batch_size = 2, 5000, 256
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
    labels = rng.integers(len(centers), size=n_samples)
    features = centers[labels] + rng.normal(scale=0.8, size=(n_samples, dim))
    lambda_ = 2.0
    batches = _batches(features, batch_size)

    model = _fit(batches, lambda_=lambda_, maximum_centroids=64)

    assert sum(model.repair_history_) > 0, "expected repairs in overlapping d=2 regime"
    _assert_centers_close(model.cluster_centers_, sequential_centers(batches, lambda_=lambda_, maximum_centroids=64))


def test_predict_returns_nearest_center() -> None:
    features = _separated_blobs(dim=64, n_samples=400, true_k=4)
    model = _fit(_batches(features, 100), lambda_=8.0 * 64, maximum_centroids=32)

    centers = np.asarray(model.cluster_centers_)
    nearest = np.argmin(np.sum((features[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2), axis=1)
    np.testing.assert_array_equal(model.predict(features), nearest)


def test_histories_length_after_fit() -> None:
    """load_, drift_, eta_, repair_ and certified_history_ hold one entry per processed batch."""
    features = _features(100, 8)
    model = _fit([features[:30], features[30:60], features[60:]], lambda_=2.0)

    assert len(model.load_history_) == 3
    assert len(model.drift_history_) == 3
    assert len(model.eta_history_) == 3
    assert len(model.repair_history_) == 3
    assert len(model.certified_history_) == 3


def test_empty_batch_is_ignored() -> None:
    features = _features(30, 8)
    model = _fit([np.empty((0, 8)), features, np.empty((0, 8))], lambda_=2.0)

    assert len(model.repair_history_) == 1
    _assert_centers_close(model.cluster_centers_, sequential_centers([features], lambda_=2.0, maximum_centroids=MAX_CENTROIDS))


def test_nonpositive_maximum_centroids_is_rejected() -> None:
    with pytest.raises(ValueError, match="maximum_centroids"):
        EPOC(lambda_=1.0, maximum_centroids=0)


@dataclass
class _Instance:
    batches: list[list[int]]
    features: dict[int, np.ndarray]


def test_fit_returns_labels_after_every_batch() -> None:
    features = _features(60, 4)
    instance = _Instance(batches=[list(range(30)), list(range(30, 60))], features={i: features[i] for i in range(60)})
    solution = fit(instance, EPOCConfig(lambda_=2.0, maximum_centroids=16, random_state=SEED))

    assert [len(step.labels) for step in solution.steps] == [30, 60]
    assert solution.distortion >= 0.0
