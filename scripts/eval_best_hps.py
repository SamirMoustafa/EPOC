#!/usr/bin/env python3
"""Evaluate manuscript methods at fixed best hyperparameters (no Optuna).

Loads knobs from ``scripts/best_hyperparams.py`` (README table), runs each
method over ``--random-states`` on the test split, and prints the same
``=== SUMMARY ===`` PrettyTable used by ``sweep_hyperparams.py``.

``epoc`` is included by default and reuses the Online HPs (same trajectory
under full OpenMP). Optuna discovery remains in ``scripts/sweep_hyperparams.py``.

Examples::

    uv run python scripts/eval_best_hps.py --dataset mnist \\
        > logs/main/datasets/mnist.txt 2>&1
    uv run python scripts/eval_best_hps.py --dataset mnist --methods online epoc gemm_epoc
    # Parallel timing at OMP=16 (do not overwrite OMP=1 quality logs):
    OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close \\
      uv run python scripts/eval_best_hps.py --dataset mnist \\
        > logs/main/datasets_full_omp/mnist.txt 2>&1
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from prettytable import PrettyTable

REPO = Path(__file__).resolve().parents[1]
# scripts/ before REPO so we never shadow with a stale root run_experiments.py
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]

from best_hyperparams import BEST_HPS, PAPER_DATASETS
from run_experiments import METHOD_NAMES
from run_experiments import _run_method_impl as run_method_impl

from datasets import get_config, load_dataset

# EPOC shares Online HPs; insert it between online and gemm_epoc for readable tables.
_BASE_METHODS = tuple(m for m in METHOD_NAMES if m in next(iter(BEST_HPS.values())))
DEFAULT_METHODS: tuple[str, ...] = ()
for _m in _BASE_METHODS:
    DEFAULT_METHODS = (*DEFAULT_METHODS, _m)
    if _m == "online":
        DEFAULT_METHODS = (*DEFAULT_METHODS, "epoc")
ALLOWED_METHODS = DEFAULT_METHODS
DEFAULT_TEST_SEEDS = tuple(range(10))


def format_mean_std(mean: float | None, std: float | None, precision: int) -> str:
    if mean is None or std is None:
        return ""
    return f"{mean:.{precision}f}+-{std:.{precision}f}"


def _hps_for(dataset_name: str, method: str) -> dict[str, Any] | None:
    dataset_hps = BEST_HPS[dataset_name]
    if method == "epoc":
        online = dataset_hps.get("online")
        return dict(online) if online is not None else None
    hp = dataset_hps.get(method)
    return dict(hp) if hp is not None else None


def _parameters_for_summary(method: str, hp: dict[str, Any]) -> dict[str, Any]:
    """Match the SUMMARY cell layout used by ``sweep_hyperparams.print_summary``."""
    row: dict[str, Any] = {}
    if "lambda_" in hp:
        row["lambda_"] = float(hp["lambda_"])
    if "batch_size" in hp:
        row["batch_size"] = int(hp["batch_size"])
    if method not in ("online", "epoc", "gemm_epoc"):
        if "max_iter" in hp:
            row["max_iter"] = int(hp["max_iter"])
        if "n_init" in hp:
            row["n_init"] = int(hp["n_init"])
    if method in ("p_dp_means", "dace", "dace_pdc_dp_means"):
        row["processes"] = int(hp.get("processes", 4 if method.startswith("dace") else 1))
    if "maximum_centroids" in hp:
        row["maximum_centroids"] = int(hp["maximum_centroids"])
    if method == "dp_means":
        row["permute_order"] = bool(hp.get("permute_order", True))
    return row


def _evaluate_method(method: str, *, dataset_name: str, hp: dict[str, Any], data_seed: int, n_clusters: int, test_seeds: list[int], train_fraction: float) -> dict[str, Any]:
    batch_size = int(hp.get("batch_size", get_config(dataset_name).batch_size))
    dataset = load_dataset(dataset_name, seed=data_seed, batch_size=batch_size, train_fraction=train_fraction, subsample_seed=42)
    args = argparse.Namespace(
        data_seed=data_seed,
        random_state=0,
        lambda_=float(hp.get("lambda_", 1.0)),
        n_clusters=n_clusters,
        max_iter=int(hp.get("max_iter", 100)),
        n_init=int(hp.get("n_init", 10)),
        batch_size=batch_size,
        processes=int(hp.get("processes", 1)),
        maximum_centroids=int(hp.get("maximum_centroids", 64)),
        permute_order=bool(hp.get("permute_order", True)),
        train_fraction=train_fraction,
    )

    print(f"\n{'=' * 72}\nMETHOD={method}  dataset={dataset_name}  hp={hp}\n{'=' * 72}", flush=True)
    print(f"\n=== TEST ({len(test_seeds)} seeds) ===", flush=True)
    scores: list[float] = []
    ks: list[int] = []
    times_ms: list[float] = []
    for seed in test_seeds:
        args.random_state = int(seed)
        t0 = time.monotonic()
        nmi, k = run_method_impl(method, dataset, args, eval_split="test")
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        scores.append(nmi)
        ks.append(k)
        times_ms.append(elapsed_ms)
        print(f"  seed={seed} NMI={nmi:.4f} K={k} ({elapsed_ms:.0f}ms)", flush=True)

    def mean_std(values: list[float]) -> tuple[float, float]:
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        return mean, std

    nmi_mean, nmi_std = mean_std(scores)
    k_mean, k_std = mean_std([float(k) for k in ks])
    t_mean, t_std = mean_std(times_ms)
    return {"method": method, "ok": True, **_parameters_for_summary(method, hp), "nmi_mean": nmi_mean, "nmi_std": nmi_std, "k_mean": k_mean, "k_std": k_std, "elapsed_mean_ms": round(t_mean, 1), "elapsed_std_ms": round(t_std, 1)}


def print_summary(rows: list[dict[str, Any]]) -> None:
    table = PrettyTable()
    table.field_names = ["Method", "NMI", "K", "lambda", "batch", "max_iter", "n_init", "processes", "max_centroids", "permute", "time(ms)"]
    table.align["Method"] = "l"
    for column in table.field_names[1:]:
        table.align[column] = "r"

    for row in rows:
        if not row.get("ok"):
            print(f"NO RESULT  {row['method']}: {row.get('reason')}", flush=True)
            continue
        lambda_cell = f"{row['lambda_']:g}" if "lambda_" in row else ""
        cells = [
            row["method"],
            format_mean_std(row.get("nmi_mean"), row.get("nmi_std"), 4),
            format_mean_std(row.get("k_mean"), row.get("k_std"), 1),
            lambda_cell,
            row.get("batch_size", ""),
            row.get("max_iter", ""),
            row.get("n_init", ""),
            row.get("processes", ""),
            row.get("maximum_centroids", ""),
            row.get("permute_order", ""),
            format_mean_std(row.get("elapsed_mean_ms"), row.get("elapsed_std_ms"), 0),
        ]
        table.add_row(cells)

    print(f"\n=== SUMMARY ===\n{table}\n", flush=True)


def print_speedups(rows: list[dict[str, Any]]) -> None:
    """Online-relative wall-clock speedups for EPOC / GEMM-EPOC (mean fit time)."""
    by_method = {r["method"]: r for r in rows if r.get("ok")}
    online = by_method.get("online")
    if online is None or not online.get("elapsed_mean_ms"):
        return
    t_ref = float(online["elapsed_mean_ms"])
    print("=== SPEEDUP vs online (mean fit time) ===", flush=True)
    print(f"  OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')!r}  "
          f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '')!r}  "
          f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', '')!r}", flush=True)
    for method in ("epoc", "gemm_epoc"):
        row = by_method.get(method)
        if row is None or not row.get("elapsed_mean_ms"):
            continue
        t = float(row["elapsed_mean_ms"])
        speedup = t_ref / t if t > 0 else float("inf")
        print(f"  online / {method} = {speedup:.3f}x   "
              f"(online {t_ref:.0f}ms, {method} {t:.0f}ms; "
              f"NMI online={online['nmi_mean']:.4f} {method}={row['nmi_mean']:.4f})", flush=True)
    print(flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(PAPER_DATASETS))
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=list(ALLOWED_METHODS), metavar="METHOD")
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--random-states", type=int, nargs="+", default=list(DEFAULT_TEST_SEEDS), metavar="RS")
    args = parser.parse_args(argv)

    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be in (0, 1]")

    cfg = get_config(args.dataset)
    data_seed = args.data_seed if args.data_seed is not None else cfg.data_seed
    print(
        f"dataset={args.dataset}  methods={args.methods}  seeds={args.random_states}  "
        f"(fixed best HPs)  OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')!r}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for method in args.methods:
        hp = _hps_for(args.dataset, method)
        if hp is None:
            rows.append({"method": method, "ok": False, "reason": f"no best HPs for {args.dataset}/{method}"})
            continue
        try:
            rows.append(_evaluate_method(method, dataset_name=args.dataset, hp=hp, data_seed=data_seed, n_clusters=cfg.n_clusters, test_seeds=list(args.random_states), train_fraction=args.train_fraction))
        except Exception as exc:
            print(f"FAILED {method}: {exc}", flush=True)
            rows.append({"method": method, "ok": False, "reason": str(exc)})

    print_summary(rows)
    print_speedups(rows)
    return 0 if all(r.get("ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
