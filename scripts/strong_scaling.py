#!/usr/bin/env python3
"""Strong scaling: fixed N,d,b; vary OMP_NUM_THREADS.

Reports mean±std wall-clock for online / epoc / speculate_only.
Must set OMP_NUM_THREADS *before* importing the C++ extension in each
subprocess (OpenMP reads the env at library init).

Example::

    uv run python scripts/strong_scaling.py \\
        --n 1000000 --d 256 --repeats 5 \\
        --threads 1 2 4 8 10 > logs/ablation/strong_scaling_N1e6_d256.txt
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _worker_code() -> str:
    return r"""
import os, time, numpy as np
from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans

n = int(os.environ["SS_N"])
d = int(os.environ["SS_D"])
n_batches = int(os.environ["SS_NBATCHES"])
true_k = int(os.environ["SS_TRUE_K"])
lambda_per_dim = float(os.environ["SS_LAMBDA_PER_DIM"])
max_centroids = int(os.environ["SS_MAX_CENTROIDS"])
repeats = int(os.environ["SS_REPEATS"])
seed = int(os.environ["SS_SEED"])
variant = os.environ["SS_VARIANT"]
threads = int(os.environ["OMP_NUM_THREADS"])

batch = n // n_batches
rng = np.random.default_rng(seed)
centers = rng.normal(scale=50.0, size=(true_k, d))
labels = rng.integers(0, true_k, size=n)
X = centers[labels] + rng.normal(size=(n, d))
X = np.ascontiguousarray(X, dtype=np.float64)

times = []
for r in range(repeats):
    model = MiniBatchPDCDPMeans(
        lambda_=lambda_per_dim * d,
        maximum_centroids=max_centroids,
        random_state=seed,
        _start_index=3,
        variant=variant,
    )
    t0 = time.perf_counter()
    for i in range(n_batches):
        model.partial_fit(X[i * batch : (i + 1) * batch])
    times.append((time.perf_counter() - t0) * 1000.0)

arr = np.asarray(times)
print(f"{variant}\t{threads}\t{arr.mean():.3f}\t{arr.std(ddof=1) if len(arr)>1 else 0.0:.3f}")
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--n-batches", type=int, default=1024)
    p.add_argument("--true-k", type=int, default=8)
    p.add_argument("--lambda-per-dim", type=float, default=8.0)
    p.add_argument("--maximum-centroids", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 10])
    p.add_argument("--variants", nargs="+", default=["online", "epoc", "speculate_only"])
    args = p.parse_args()

    env_base = os.environ.copy()
    env_base.update(
        {
            "SS_N": str(args.n),
            "SS_D": str(args.d),
            "SS_NBATCHES": str(args.n_batches),
            "SS_TRUE_K": str(args.true_k),
            "SS_LAMBDA_PER_DIM": str(args.lambda_per_dim),
            "SS_MAX_CENTROIDS": str(args.maximum_centroids),
            "SS_REPEATS": str(args.repeats),
            "SS_SEED": str(args.seed),
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONPATH": str(ROOT) + os.pathsep + env_base.get("PYTHONPATH", ""),
        }
    )

    print(f"# strong scaling  N={args.n} d={args.d} batches={args.n_batches} repeats={args.repeats} variants={args.variants}", flush=True)
    print("variant\tthreads\tmean_ms\tstd_ms", flush=True)

    for t in args.threads:
        for v in args.variants:
            env = env_base.copy()
            env["OMP_NUM_THREADS"] = str(t)
            env["SS_VARIANT"] = v
            print(f"# running {v} p={t} ...", flush=True)
            proc = subprocess.run([sys.executable, "-c", _worker_code()], cwd=str(ROOT), env=env, check=False, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"worker failed: {v} p={t}")
            # last non-empty stdout line is the TSV row
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            print(lines[-1], flush=True)


if __name__ == "__main__":
    main()
