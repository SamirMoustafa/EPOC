"""Equivalence tests for C++ maotai DP-Means using regression fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parallel_online_minibatch_dp_means import fit_maotai_dp

LAMBDAS = [0.5, 1.0, 5.0]
DIMS = [2, 8]
N_SAMPLES = [500, 2000]
MAX_ITER = 10

_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_baselines.npz"
_fixtures = np.load(_FIXTURES_PATH, allow_pickle=False)


def _golden(key: str) -> np.ndarray:
    return np.asarray(_fixtures[key], dtype=np.float64)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
def test_maotai_dp_matches_golden(dim: int, lambda_: float, n_samples: int) -> None:
    """C++ maotai with permute_order=False must match golden (captured with
    the same setting)."""
    key = f"maotai_dp_n{n_samples}_d{dim}_lam{lambda_}"
    features = _golden(f"{key}_features")
    expected = _golden(key)

    actual = fit_maotai_dp(features, lambda_=lambda_, max_iter=MAX_ITER, permute_order=False, seed=0)

    assert actual.shape == expected.shape, f"K mismatch: {actual.shape} vs {expected.shape}"

    from tests.test_equivalence import _assert_centers_equivalent

    # Regression baseline tolerance (float noise across platforms).
    _assert_centers_equivalent(features, actual, expected, rtol=1e-6, atol=1e-6)
