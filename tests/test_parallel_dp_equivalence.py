"""Equivalence tests for C++ P-DP-Means using committed regression fixtures.

Fixtures: tests/fixtures/golden_baselines.npz (regenerate via scripts/capture_golden_fixtures.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parallel_online_minibatch_dp_means import fit_parallel_dp

SEED = 42
LAMBDAS = [0.5, 1.0, 5.0]
DIMS = [2, 8]
N_SAMPLES = [500, 2000]
MAX_ITER = 10

_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_baselines.npz"
_fixtures = np.load(_FIXTURES_PATH, allow_pickle=False)


def _golden(key: str) -> np.ndarray:
    return np.asarray(_fixtures[key], dtype=np.float64)


# ---------------------------------------------------------------------------
# Test: num_threads=1 vs golden parallel_dp (processes=1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
def test_num_threads_1_matches_golden(dim: int, lambda_: float, n_samples: int) -> None:
    key = f"parallel_dp_n{n_samples}_d{dim}_lam{lambda_}"
    features = _golden(f"{key}_features")
    expected = _golden(key)

    actual = fit_parallel_dp(features, lambda_=lambda_, max_iter=MAX_ITER, num_threads=1)

    assert actual.shape == expected.shape, f"K mismatch: {actual.shape} vs {expected.shape}"

    # Per-point min squared distances should match (centers equivalent up
    # to permutation).
    from tests.test_equivalence import _min_sq_distances

    actual_sq = _min_sq_distances(features, actual)
    expected_sq = _min_sq_distances(features, expected)
    np.testing.assert_allclose(actual_sq, expected_sq, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# Smoke tests (no golden needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_threads", [2, 4])
def test_num_threads_gt_1_smoke(num_threads: int) -> None:
    features = np.random.default_rng(SEED).normal(size=(500, 4))
    centers = fit_parallel_dp(features, lambda_=1.0, max_iter=MAX_ITER, num_threads=num_threads)
    assert centers.ndim == 2
    assert centers.shape[0] >= 1
    assert centers.shape[1] == 4


def test_objective_decreases_monotonically() -> None:
    from parallel_online_minibatch_dp_means._solver_cpp import ParallelDPMeans

    features = np.random.default_rng(SEED).normal(size=(500, 4))
    solver = ParallelDPMeans()
    solver.fit(features, lambda_=1.0, max_iter=MAX_ITER, num_threads=1)

    obj = solver.objective_history_
    assert len(obj) >= 2
    for i in range(1, len(obj)):
        assert obj[i] <= obj[i - 1] + 1e-13


def test_converges_before_max_iter() -> None:
    from parallel_online_minibatch_dp_means._solver_cpp import ParallelDPMeans

    features = np.random.default_rng(SEED).normal(size=(1000, 2))
    solver = ParallelDPMeans()
    solver.fit(features, lambda_=2.0, max_iter=100, num_threads=1)
    assert solver.n_iter_ < 100
