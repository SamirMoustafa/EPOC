"""Equivalence tests for C++ DACE using committed regression fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parallel_online_minibatch_dp_means import fit_dace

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
# Test: num_partitions=1, maotai subroutine vs golden DACE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("lambda_", LAMBDAS)
@pytest.mark.parametrize("n_samples", N_SAMPLES)
def test_dace_maotai_p1_matches_golden(dim: int, lambda_: float, n_samples: int) -> None:
    key = f"dace_maotai_n{n_samples}_d{dim}_lam{lambda_}"
    features = _golden(f"{key}_features")
    expected = _golden(key)

    actual = fit_dace(features, lambda_=lambda_, num_partitions=1, subroutine="maotai", seed=SEED)

    assert actual.ndim == 2
    assert expected.ndim == 2
    assert actual.shape[0] >= 1
    assert expected.shape[0] >= 1

    # C++ port vs committed regression baseline.
    from tests.test_equivalence import _assert_centers_equivalent

    _assert_centers_equivalent(features, actual, expected, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Test: num_partitions=1, sklearn subroutine (smoke — sklearn is
# non-deterministic in the reference)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("subroutine", ["sklearn"])
def test_dace_sklearn_p1_smoke(subroutine: str) -> None:
    """Sklearn subroutine produces valid centres (NMI smoke check)."""
    features = np.random.default_rng(SEED).normal(size=(200, 4))

    centers = fit_dace(features, lambda_=1.0, num_partitions=1, subroutine=subroutine, seed=SEED)
    assert centers.ndim == 2
    assert centers.shape[0] >= 1
    assert centers.shape[1] == 4


# ---------------------------------------------------------------------------
# Partition equivalence (independent of paper_code — Annoy produces same
# results in C++ and Python)
# ---------------------------------------------------------------------------


def test_partition_sizes_match_python() -> None:
    from annoy import AnnoyIndex
    from parallel_online_minibatch_dp_means._solver_cpp import DACEMeans

    features = np.random.default_rng(SEED).normal(size=(500, 4))
    n_partitions = 4

    # C++ partition sizes
    solver = DACEMeans()
    solver.fit(features, lambda_=1.0, num_partitions=n_partitions, subroutine="maotai", max_iter=1)
    cpp_sizes = solver.partition_sizes_

    # Python partition sizes
    n, d = features.shape
    t = AnnoyIndex(d, "euclidean")
    for i in range(n):
        t.add_item(i, features[i].tolist())
    t.build(10)

    labels = np.ones(n, dtype=int) * -1
    chunk_size = n // n_partitions
    min_idx = 0

    py_sizes = []
    for p in range(n_partitions):
        target = chunk_size
        if p == n_partitions - 1:
            target += n % n_partitions
        cur_indices = t.get_nns_by_item(min_idx, n, include_distances=False)
        assigned = 0
        for ni in cur_indices:
            if labels[ni] == -1:
                labels[ni] = p
                assigned += 1
                if assigned >= target:
                    break
        py_sizes.append(assigned)
        if p == n_partitions - 1:
            break
        while min_idx < n and labels[min_idx] != -1:
            min_idx += 1

    assert cpp_sizes == py_sizes, f"Partition size mismatch: C++ {cpp_sizes} vs Python {py_sizes}"


# ---------------------------------------------------------------------------
# Multi-partition smoke
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("subroutine", ["maotai", "sklearn"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_dace_multi_partition_smoke(subroutine: str, num_threads: int) -> None:
    features = np.random.default_rng(SEED).normal(size=(200, 4))

    centers = fit_dace(features, lambda_=1.0, num_partitions=4, subroutine=subroutine, num_threads=num_threads, seed=SEED)

    assert centers.ndim == 2
    assert centers.shape[0] >= 4
    assert centers.shape[1] == 4
