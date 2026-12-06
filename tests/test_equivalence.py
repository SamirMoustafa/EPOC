"""Equivalence tests for EPOC.

The reference is the plain-NumPy sequential algorithm in ``sequential_reference.py``.
EPOC must reproduce its trajectory up to floating-point rounding, for every metric:
the same number of centroids, and the same centroids to 1e-10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from epoc import EPOC, EPOCConfig, fit
from epoc.metrics import METRICS

from .sequential_reference import sequential_centers

SEED = 42
MAX_CENTROIDS = 512

# lambda_ values per metric, in that metric's units. A new metric adds an entry here.
METRIC_LAMBDAS = {"euclidean": [0.01, 1.0, 2.0], "cosine": [0.05, 0.3, 1.0]}
CASES = [(metric, lambda_) for metric, lambdas in METRIC_LAMBDAS.items() for lambda_ in lambdas]
LAMBDA = {"euclidean": 2.0, "cosine": 0.3}  # one moderate value per metric for the single-case tests
DIMS = [8, 16]
N_SAMPLES = [50, 100, 200]
MINIBATCH_SIZES = [20, 50, 100]


def _features(n: int, dim: int) -> np.ndarray:
    return np.random.default_rng(SEED).normal(size=(n, dim))


def _batches(features: np.ndarray, batch_size: int) -> list[np.ndarray]:
    return [features[start : start + batch_size] for start in range(0, len(features), batch_size)]


def _fit(batches: list[np.ndarray], *, lambda_: float, maximum_centroids: int = MAX_CENTROIDS, metric: str = "euclidean") -> EPOC:
    model = EPOC(lambda_=lambda_, maximum_centroids=maximum_centroids, random_state=SEED, _start_index=0, metric=metric)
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
@pytest.mark.parametrize(("metric", "lambda_"), CASES)
@pytest.mark.parametrize("dim", DIMS)
def test_matches_sequential(dim: int, metric: str, lambda_: float, n_samples: int, batch_size: int) -> None:
    batches = _batches(_features(n_samples, dim), batch_size)
    model = _fit(batches, lambda_=lambda_, metric=metric)
    expected = sequential_centers(batches, lambda_=lambda_, maximum_centroids=MAX_CENTROIDS, metric=metric)
    _assert_centers_close(model.cluster_centers_, expected)


@pytest.mark.parametrize("metric", METRIC_LAMBDAS)
def test_respects_maximum_centroids(metric: str) -> None:
    """The cap on the codebook size binds: EPOC and the reference both stop at it."""
    batches = _batches(_features(200, 8), 20)
    model = _fit(batches, lambda_=0.01, maximum_centroids=4, metric=metric)
    expected = sequential_centers(batches, lambda_=0.01, maximum_centroids=4, metric=metric)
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


def test_fit_supports_cosine() -> None:
    features = _features(60, 4)
    instance = _Instance(batches=[list(range(30)), list(range(30, 60))], features={i: features[i] for i in range(60)})
    solution = fit(instance, EPOCConfig(lambda_=0.3, maximum_centroids=16, random_state=SEED, metric="cosine"))

    assert [len(step.labels) for step in solution.steps] == [30, 60]
    assert 0.0 <= solution.distortion <= 2.0 * 60  # every cosine distance lies in [0, 2]


# --- input checks, every metric -----------------------------------------------------------------


def test_unknown_metric_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown metric"):
        EPOC(lambda_=1.0, maximum_centroids=8, metric="manhattan")


def test_predict_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="partial_fit"):
        EPOC(lambda_=1.0, maximum_centroids=4).predict(_features(3, 4))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("metric", METRIC_LAMBDAS)
def test_rejected_batch_leaves_the_model_unchanged(metric: str, bad: float) -> None:
    features = _features(40, 4)
    model = _fit([features[:20]], lambda_=LAMBDA[metric], metric=metric)
    before = np.array(model.cluster_centers_)
    broken = features[20:].copy()
    broken[3, 1] = bad

    with pytest.raises(ValueError, match="finite"):
        model.partial_fit(broken)

    np.testing.assert_array_equal(model.cluster_centers_, before)
    assert len(model.repair_history_) == 1


@pytest.mark.parametrize("metric", METRIC_LAMBDAS)
def test_rejects_input_that_is_not_a_matrix(metric: str) -> None:
    model = EPOC(lambda_=LAMBDA[metric], maximum_centroids=8, metric=metric)

    for wrong in (np.ones(5), np.ones((2, 3, 4)), np.ones((4, 0))):
        with pytest.raises(ValueError, match="2-D"):
            model.partial_fit(wrong)

    assert model.cluster_centers_ is None


@pytest.mark.parametrize("metric", METRIC_LAMBDAS)
def test_rejects_dimension_change(metric: str) -> None:
    features = _features(40, 4)
    model = _fit([features[:20]], lambda_=LAMBDA[metric], metric=metric)

    for wrong in (features[20:, :3], np.hstack([features[20:], features[20:, :1]])):
        with pytest.raises(ValueError, match="dimensions"):
            model.partial_fit(wrong)
        with pytest.raises(ValueError, match="dimensions"):
            model.predict(wrong)

    assert len(model.repair_history_) == 1


@pytest.mark.parametrize("metric", METRIC_LAMBDAS)
def test_strided_and_fortran_input_match_contiguous(metric: str) -> None:
    """The engine reads raw memory, so the wrapper must hand it contiguous rows."""
    wide = _features(120, 16)
    contiguous = np.ascontiguousarray(wide[:, ::2])
    expected = _fit(_batches(contiguous, 40), lambda_=LAMBDA[metric], metric=metric).cluster_centers_

    for variant in (wide[:, ::2], np.asfortranarray(contiguous)):
        model = _fit(_batches(variant, 40), lambda_=LAMBDA[metric], metric=metric)
        np.testing.assert_array_equal(model.cluster_centers_, expected)
        np.testing.assert_array_equal(model.predict(variant), model.predict(contiguous))


# --- cosine -------------------------------------------------------------------------------------


def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("lambda_", [0.0, 1e-12, 2.0, 64.0, float("nan")])
def test_cosine_rejects_lambda_outside_its_domain(lambda_: float) -> None:
    """lambda_ is a distance 1 - cos in [0, 2]. A squared-Euclidean value would silently give one cluster."""
    with pytest.raises(ValueError, match="lambda_"):
        EPOC(lambda_=lambda_, maximum_centroids=8, metric="cosine")


def test_cosine_rejects_rows_without_direction() -> None:
    features = _features(20, 4)
    features[7] = 0.0
    model = EPOC(lambda_=0.3, maximum_centroids=8, metric="cosine")

    with pytest.raises(ValueError, match="non-zero"):
        model.partial_fit(features)

    assert model.cluster_centers_ is None


def test_cosine_centers_are_unit_directions_and_predict_picks_the_most_similar() -> None:
    features = _features(400, 16)
    model = _fit(_batches(features, 100), lambda_=0.3, metric="cosine")

    centers = np.asarray(model.cluster_centers_)
    np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(features), np.argmax(_unit_rows(features) @ centers.T, axis=1))


def test_cosine_ignores_row_scale() -> None:
    features = _features(300, 8)
    scales = np.exp(np.random.default_rng(1).uniform(-20.0, 20.0, size=(300, 1)))
    plain = _fit(_batches(features, 50), lambda_=0.3, metric="cosine")
    scaled = _fit(_batches(features * scales, 50), lambda_=0.3, metric="cosine")

    _assert_centers_close(scaled.cluster_centers_, np.asarray(plain.cluster_centers_), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(scaled.predict(features * scales), plain.predict(features))


def test_cosine_handles_extreme_row_magnitudes() -> None:
    """Rows near the float64 limits normalise without overflow or underflow, exactly as their unscaled twins."""
    features = _features(200, 8)
    exponents = np.random.default_rng(2).integers(-900, 900, size=(200, 1), dtype=np.int32)
    plain = _fit(_batches(features, 50), lambda_=0.3, metric="cosine")
    extreme = _fit(_batches(np.ldexp(features, exponents), 50), lambda_=0.3, metric="cosine")

    np.testing.assert_array_equal(extreme.cluster_centers_, plain.cluster_centers_)


def test_cosine_matches_sequential_when_repairs_fire() -> None:
    """Overlapping directions in the plane: speculative labels often differ from the sequential ones."""
    rng = np.random.default_rng(0)
    angles = np.radians(rng.choice([0.0, 25.0, 50.0, 75.0], size=5000) + rng.normal(scale=15.0, size=5000))
    features = np.column_stack([np.cos(angles), np.sin(angles)]) * rng.uniform(0.5, 2.0, size=(5000, 1))
    batches = _batches(features, 256)

    model = _fit(batches, lambda_=0.03, maximum_centroids=64, metric="cosine")

    assert sum(model.repair_history_) > 0, "expected repairs in the overlapping regime"
    _assert_centers_close(model.cluster_centers_, sequential_centers(batches, lambda_=0.03, maximum_centroids=64, metric="cosine"))


def test_cosine_cancelling_resultant_has_no_direction() -> None:
    """Rows that sum to zero leave no direction: the centroid is the zero vector until a row joins it."""
    first = np.array([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    second = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
    model = _fit([first], lambda_=0.3, metric="cosine")

    np.testing.assert_array_equal(model.cluster_centers_, [[0.0, 0.0], [1.0, 0.0]])

    model.partial_fit(second)
    expected = sequential_centers([first, second], lambda_=0.3, maximum_centroids=MAX_CENTROIDS, metric="cosine")
    _assert_centers_close(model.cluster_centers_, expected)


def test_cosine_copies_of_one_direction_never_open_a_centroid() -> None:
    """Copies sit at distance 0 up to rounding. The smallest accepted lambda_ stays above that noise."""
    row = np.random.default_rng(3).normal(size=(1, 16))
    scales = np.exp(np.random.default_rng(4).uniform(-5.0, 5.0, size=(300, 1)))

    model = _fit(_batches(row * scales, 100), lambda_=1e-9, metric="cosine")

    assert len(model.cluster_centers_) == 1


def test_cosine_has_no_certificate() -> None:
    model = _fit(_batches(_features(300, 8), 100), lambda_=0.05, metric="cosine")

    assert len(model.cluster_centers_) >= 2
    assert model.drift_history_ == [-1.0] * 3
    assert model.load_history_ == [-1.0] * 3
    assert model.eta_history_ == [0.0] * 3
    assert model.certified_history_[1:] == [0.0, 0.0]  # K = 1 in the first batch certifies it trivially


def test_cosine_repeated_fits_are_identical() -> None:
    batches = _batches(_features(1500, 16), 500)  # batches above the parallel threshold
    first = _fit(batches, lambda_=0.3, metric="cosine")
    second = _fit(batches, lambda_=0.3, metric="cosine")

    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
