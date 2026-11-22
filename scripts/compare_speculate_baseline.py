#!/usr/bin/env python3
"""Compare online / epoc / speculate_only at fixed best hyperparameters.

Uses the Online λ / batch / max_centroids from the README best-HP table
(highest test NMI). No sweep-log parsing.

Reports NMI, K, wall time, train-label agreement vs online, and EPOC mean
repairs. Canonical numbers for manuscript revision R1 (frozen-snapshot
baseline).

Examples::

    uv run python scripts/compare_speculate_baseline.py --only mnist
    uv run python scripts/compare_speculate_baseline.py \\
        --only gauss_2d,mnist,covertype --random-states 0 1 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from prettytable import PrettyTable

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from best_hyperparams import PAPER_DATASETS, online_hps
from run_experiments import _batches, nmi

from datasets import get_config, load_dataset
from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans

VARIANTS = ("online", "epoc", "speculate_only")
DEFAULT_RANDOM_STATES = tuple(range(10))


def _fit_variant(variant: str, batches: list[np.ndarray], *, lambda_: float, maximum_centroids: int, random_state: int) -> tuple[MiniBatchPDCDPMeans, float]:
    model = MiniBatchPDCDPMeans(lambda_=lambda_, maximum_centroids=maximum_centroids, random_state=random_state, variant=variant)  # type: ignore[arg-type]
    t0 = time.perf_counter()
    for batch in batches:
        model.partial_fit(batch)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return model, elapsed_ms


def _label_agreement(ref_labels: np.ndarray, other_labels: np.ndarray) -> float:
    if len(ref_labels) == 0:
        return 1.0
    return float(np.mean(ref_labels == other_labels))


def run_dataset(name: str, *, random_states: tuple[int, ...]) -> PrettyTable:
    cfg = get_config(name)
    lambda_, batch_size, maximum_centroids = online_hps(name)

    print(f"\n=== {name} ===  λ={lambda_:g}  batch={batch_size}  max_centroids={maximum_centroids}  (hardcoded best Online)", flush=True)

    dataset = load_dataset(name, seed=cfg.data_seed, batch_size=batch_size)
    # Batches depend only on data_seed + batch_size for a fixed dataset layout;
    # random_state affects only the first-centroid pick inside the solver.
    batches = _batches(dataset)
    train_x = dataset.train_x
    test_x, test_y = dataset.test_x, dataset.test_y

    # Accumulators per variant.
    nmis: dict[str, list[float]] = {v: [] for v in VARIANTS}
    ks: dict[str, list[int]] = {v: [] for v in VARIANTS}
    times: dict[str, list[float]] = {v: [] for v in VARIANTS}
    agrees: dict[str, list[float]] = {v: [] for v in VARIANTS}
    mean_repairs: list[float] = []

    for rs in random_states:
        print(f"  random_state={rs} ...", flush=True)
        models: dict[str, MiniBatchPDCDPMeans] = {}
        for variant in VARIANTS:
            model, elapsed_ms = _fit_variant(variant, batches, lambda_=lambda_, maximum_centroids=maximum_centroids, random_state=rs)
            centers = model.cluster_centers_
            assert centers is not None
            models[variant] = model
            nmis[variant].append(nmi(centers, test_x, test_y))
            ks[variant].append(int(centers.shape[0]))
            times[variant].append(elapsed_ms)

        ref_labels = models["online"].predict(train_x)
        for variant in VARIANTS:
            agrees[variant].append(_label_agreement(ref_labels, models[variant].predict(train_x)))

        repair_hist = models["epoc"].repair_history_
        mean_repairs.append(float(np.mean(repair_hist)) if repair_hist else 0.0)

    table = PrettyTable()
    table.field_names = ["variant", "NMI", "K", "time(ms)", "agree@online", "epoc mean R"]
    table.align = "r"
    table.align["variant"] = "l"
    epoc_r = f"{np.mean(mean_repairs):.3f}"
    for variant in VARIANTS:
        nmi_arr = np.array(nmis[variant])
        k_arr = np.array(ks[variant], dtype=float)
        t_arr = np.array(times[variant])
        a_arr = np.array(agrees[variant])
        nmi_s = f"{nmi_arr.mean():.4f}+-{nmi_arr.std(ddof=1):.4f}" if len(nmi_arr) > 1 else f"{nmi_arr.mean():.4f}"
        k_s = f"{k_arr.mean():.1f}+-{k_arr.std(ddof=1):.1f}" if len(k_arr) > 1 else f"{k_arr.mean():.1f}"
        t_s = f"{t_arr.mean():.0f}+-{t_arr.std(ddof=1):.0f}" if len(t_arr) > 1 else f"{t_arr.mean():.0f}"
        a_s = f"{a_arr.mean():.4f}+-{a_arr.std(ddof=1):.4f}" if len(a_arr) > 1 else f"{a_arr.mean():.4f}"
        table.add_row([variant, nmi_s, k_s, t_s, a_s, epoc_r if variant == "epoc" else ""])

    # Relative runtimes vs speculate_only (work-matched parallel baseline).
    if times["speculate_only"] and times["epoc"]:
        ratio = np.array(times["speculate_only"]) / np.array(times["epoc"])
        ratio_s = f"{ratio.mean():.3f}+-{ratio.std(ddof=1):.3f}" if len(ratio) > 1 else f"{ratio.mean():.3f}"
        print(f"  speculate_only / epoc = {ratio_s}", flush=True)
    if times["online"] and times["speculate_only"]:
        ratio = np.array(times["online"]) / np.array(times["speculate_only"])
        ratio_s = f"{ratio.mean():.3f}+-{ratio.std(ddof=1):.3f}" if len(ratio) > 1 else f"{ratio.mean():.3f}"
        print(f"  online / speculate_only = {ratio_s}", flush=True)

    print(table, flush=True)
    return table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=str, default=None, help="comma-separated dataset subset (default: all 9 paper datasets)")
    p.add_argument("--random-states", type=int, nargs="+", default=list(DEFAULT_RANDOM_STATES), metavar="RS")
    p.add_argument("--skip-missing-data", action="store_true", help="skip datasets whose feature cache/CSV is unavailable instead of aborting")
    args = p.parse_args(argv)

    datasets = PAPER_DATASETS
    if args.only:
        datasets = tuple(s.strip() for s in args.only.split(",") if s.strip())
        unknown = [d for d in datasets if d not in PAPER_DATASETS]
        if unknown:
            raise SystemExit(f"unknown dataset(s): {unknown}; choose from {PAPER_DATASETS}")

    rs = tuple(args.random_states)
    print(f"datasets={','.join(datasets)}  random_states={list(rs)}", flush=True)

    for name in datasets:
        try:
            run_dataset(name, random_states=rs)
        except (FileNotFoundError, ValueError, OSError) as exc:
            if args.skip_missing_data:
                print(f"SKIP {name}: {exc}", flush=True)
                continue
            raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
