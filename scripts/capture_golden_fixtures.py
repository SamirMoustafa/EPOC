#!/usr/bin/env python3
"""Capture regression fixtures for C++ solver tests (no R / paper_code).

Run after intentional solver changes to refresh tests/fixtures/golden_baselines.npz:

  python scripts/capture_golden_fixtures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parallel_online_minibatch_dp_means import fit_dace, fit_ddp_nopar, fit_maotai_dp, fit_parallel_dp

SEED = 42
N_SAMPLES = [500, 2000]
DIMS = [2, 8]
LAMBDAS = [0.5, 1.0, 5.0]
MAX_ITER = 10
OUT = ROOT / "tests/fixtures/golden_baselines.npz"


def _features(n: int, dim: int) -> np.ndarray:
    return np.random.default_rng(SEED).normal(size=(n, dim)).astype(np.float64)


def main() -> None:
    golden: dict[str, np.ndarray] = {}

    for n in N_SAMPLES:
        for dim in DIMS:
            for lam in LAMBDAS:
                features = _features(n, dim)

                key = f"parallel_dp_n{n}_d{dim}_lam{lam}"
                print(key)
                golden[key] = fit_parallel_dp(features, lambda_=lam, max_iter=MAX_ITER, num_threads=1)
                golden[f"{key}_features"] = features

                key = f"ddp_nopar_n{n}_d{dim}_lam{lam}"
                print(key)
                golden[key] = fit_ddp_nopar(features, lambda_=lam, max_iter=MAX_ITER)
                golden[f"{key}_features"] = features

                key = f"dace_maotai_n{n}_d{dim}_lam{lam}"
                print(key)
                golden[key] = fit_dace(features, lambda_=lam, num_partitions=1, subroutine="maotai", seed=SEED)
                golden[f"{key}_features"] = features

                key = f"maotai_dp_n{n}_d{dim}_lam{lam}"
                print(key)
                golden[key] = fit_maotai_dp(features, lambda_=lam, max_iter=MAX_ITER, permute_order=False, seed=0)
                golden[f"{key}_features"] = features

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **golden)
    print(f"\nSaved {len(golden)} arrays to {OUT}")


if __name__ == "__main__":
    main()
