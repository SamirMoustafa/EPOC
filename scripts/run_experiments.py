#!/usr/bin/env python3
"""Run experiments.tex baselines on the synthetic data.py dataset.

Default scores on the test split. Pass ``--eval val`` to score on validation
(for hyperparameter tuning).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any, Literal

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np

from data import Dataset
from datasets import get_config, list_datasets, load_dataset


class MethodTimeoutError(TimeoutError):
    """Raised when a single fit exceeds an explicit ``timeout_s`` passed to ``run_method``."""


# Display name + BibTeX keys for Table tab:baselines (docs/manuscript/references.bib).
# Lit-review sources under docs/literature_review/md/:
#   lloyd-1982-least-squares-quantization.md
#   sculley-2010-web-scale-k-means.md
#   kulis-jordan-2012-revisiting-k-means-dp-means.md
#   dinari-freifeld-2022-revisiting-dp-means-pdc.md
#   pan-2013-optimistic-concurrency-distributed-unsupervised.md  (P-DP-Means / OCC DP-Means)
#   jiang-2017-dace-dp-means.md
#   macqueen-1967-multivariate-observations.md
METHOD_PAPERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "kmeans": ("K-Means", ("lloyd1982least")),
    "minibatch_kmeans": ("MiniBatch K-Means", ("sculley2010web")),
    "dp_means": ("DP-Means", ("kulis2012revisiting")),
    "dc_dp_means": ("DC-DP-Means", ("dinari2022revisiting")),
    "p_dp_means": ("P-DP-Means", ("pan2013optimistic")),
    "pdc_dp_means": ("PDC-DP-Means", ("dinari2022revisiting")),
    "dace": ("DACE", ("jiang2017dace")),
    "dace_pdc_dp_means": ("DACE--PDC-DP-Means", ("jiang2017dace", "dinari2022revisiting")),
    "minibatch_pdc_dp_means": ("MiniBatch PDC-DP-Means", ("dinari2022revisiting")),
    # MacQueen updates + DP-Means λ-threshold + Dinari delayed creation (≤1 new centroid/batch).
    "online": ("Online", ("macqueen1967some", "kulis2012revisiting", "dinari2022revisiting")),
    "gemm_epoc": ("GEMM-EPOC (ours)", ()),
}

METHOD_NAMES = tuple(METHOD_PAPERS)
# One-off / ablation runners (not part of the λ sweep SUMMARY table).
ABLATION_METHODS = ("epoc", "speculate_only")
CLI_METHODS = (*METHOD_NAMES, *ABLATION_METHODS)


def nmi(centers: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    if centers.size == 0:
        return 0.0
    from sklearn.metrics import normalized_mutual_info_score
    from sklearn.metrics.pairwise import pairwise_distances_argmin

    preds = pairwise_distances_argmin(test_x, centers)
    return float(normalized_mutual_info_score(test_y, preds))


def _batches(dataset: Dataset) -> list[np.ndarray]:
    inst = dataset.instance
    return [np.array([inst.features[i] for i in batch], dtype=float) for batch in inst.batches]


def _run_method_worker(name: str, dataset: Dataset, args_dict: dict[str, Any], eval_split: Literal["val", "test"], result_queue: mp.Queue) -> None:
    try:
        args = argparse.Namespace(**args_dict)
        result = _run_method_impl(name, dataset, args, eval_split=eval_split)
        result_queue.put(("ok", result))
    except Exception as exc:
        result_queue.put(("err", exc))


def _run_method_impl(name: str, dataset: Dataset, args: argparse.Namespace, *, eval_split: Literal["val", "test"] = "test") -> tuple[float, int]:
    train_x = dataset.train_x
    if eval_split == "val":
        eval_x, eval_y = dataset.val_x, dataset.val_y
    else:
        eval_x, eval_y = dataset.test_x, dataset.test_y

    if name == "kmeans":
        from sklearn.cluster import KMeans

        centers = KMeans(n_clusters=args.n_clusters, n_init=args.n_init, max_iter=args.max_iter, random_state=args.random_state).fit(train_x).cluster_centers_
    elif name == "minibatch_kmeans":
        from sklearn.cluster import MiniBatchKMeans

        centers = MiniBatchKMeans(n_clusters=args.n_clusters, batch_size=args.batch_size, max_iter=args.max_iter, n_init=args.n_init, random_state=args.random_state).fit(train_x).cluster_centers_
    elif name == "dp_means":
        from parallel_online_minibatch_dp_means import fit_maotai_dp

        centers = fit_maotai_dp(train_x, lambda_=args.lambda_, max_iter=args.max_iter, permute_order=args.permute_order, seed=args.random_state)
    elif name == "dc_dp_means":
        from parallel_online_minibatch_dp_means import fit_ddp_nopar

        centers = fit_ddp_nopar(train_x, lambda_=args.lambda_, max_iter=args.max_iter)
    elif name == "p_dp_means":
        from parallel_online_minibatch_dp_means import fit_parallel_dp

        centers = fit_parallel_dp(train_x, lambda_=args.lambda_, max_iter=args.max_iter, num_threads=args.processes)
    elif name == "pdc_dp_means":
        from parallel_online_minibatch_dp_means import fit_dace

        # pip DPMeans Cython extension segfaults on this sklearn build; use the
        # equivalent single-chunk sklearn DP-Means path from the C++ DACE engine.
        centers = fit_dace(train_x, lambda_=args.lambda_, num_partitions=1, subroutine="sklearn", num_threads=1, max_iter=args.max_iter, seed=args.random_state)
    elif name == "dace":
        from parallel_online_minibatch_dp_means import fit_dace

        centers = fit_dace(train_x, lambda_=args.lambda_, num_partitions=args.processes, subroutine="maotai", num_threads=args.processes, max_iter=args.max_iter, seed=args.random_state)
    elif name == "dace_pdc_dp_means":
        from parallel_online_minibatch_dp_means import fit_dace

        centers = fit_dace(train_x, lambda_=args.lambda_, num_partitions=args.processes, subroutine="sklearn", num_threads=args.processes, max_iter=args.max_iter, seed=args.random_state)
    elif name == "minibatch_pdc_dp_means":
        from pdc_dp_means import MiniBatchDPMeans

        model = MiniBatchDPMeans(n_clusters=1, init=train_x[0:1], n_init=1, batch_size=args.batch_size, max_iter=args.max_iter, delta=args.lambda_, random_state=args.random_state)
        for batch in _batches(dataset):
            model.partial_fit(batch)
        centers = model.cluster_centers_
    elif name in ("online", "epoc", "speculate_only", "gemm_epoc"):
        from parallel_online_minibatch_dp_means import MiniBatchPDCDPMeans

        model = MiniBatchPDCDPMeans(lambda_=args.lambda_, maximum_centroids=args.maximum_centroids, random_state=args.random_state, variant=name)
        for batch in _batches(dataset):
            model.partial_fit(batch)
        centers = model.cluster_centers_
        assert centers is not None
    else:
        raise ValueError(name)

    return nmi(centers, eval_x, eval_y), centers.shape[0]


def run_method(name: str, dataset: Dataset, args: argparse.Namespace, *, eval_split: Literal["val", "test"] = "test", timeout_s: float | None = None) -> tuple[float, int]:
    """Fit *name* on ``dataset.train_*`` and score on the chosen eval split.

    ``eval_split="val"`` is for hyperparameter tuning; ``eval_split="test"`` is
    for final held-out reporting.

    Raises ``MethodTimeoutError`` if ``timeout_s`` is set and the fit exceeds it.
    """
    if not timeout_s:
        return _run_method_impl(name, dataset, args, eval_split=eval_split)

    # Use spawn, not fork: after OpenBLAS/sklearn runs in-process, fork deadlocks.
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_run_method_worker, args=(name, dataset, vars(args), eval_split, queue), daemon=True)
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise MethodTimeoutError(f"{name} exceeded {timeout_s:.0f}s ({timeout_s / 3600:.1f}h) limit")
    if queue.empty():
        raise MethodTimeoutError(f"{name} exited without result (limit {timeout_s:.0f}s)")
    status, payload = queue.get()
    if status == "err":
        raise payload
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run experiments.tex baselines on data.py")
    parser.add_argument("--method", required=True, choices=[*CLI_METHODS, "all"])
    parser.add_argument("--dataset", required=True, choices=list_datasets(), help="benchmark name (see datasets.py)")
    parser.add_argument("--data-seed", type=int, default=None, help="dataset seed (default: config default)")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=25.0)
    parser.add_argument("--n-clusters", type=int, default=None, help="oracle K (default: config default)")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None, help="mini-batch size (default: config default)")
    parser.add_argument("--processes", type=int, default=max(2, min(4, os.cpu_count() or 2)))
    parser.add_argument("--maximum-centroids", type=int, default=64)
    parser.add_argument("--permute-order", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Use a random subset of train points (0-1]. For quick hyperparam probes only.")
    parser.add_argument("--eval", choices=["val", "test"], default="test", help="Split to score NMI on (default: test; use val for hyperparameter tuning)")
    args = parser.parse_args(argv)

    cfg = get_config(args.dataset)
    if args.data_seed is None:
        args.data_seed = cfg.data_seed
    if args.n_clusters is None:
        args.n_clusters = cfg.n_clusters
    if args.batch_size is None:
        args.batch_size = cfg.batch_size

    methods = METHOD_NAMES if args.method == "all" else (args.method)
    dataset = load_dataset(args.dataset, seed=args.data_seed, batch_size=args.batch_size, train_fraction=args.train_fraction, subsample_seed=args.random_state)

    for name in methods:
        score, k = run_method(name, dataset, args, eval_split=args.eval)
        print(f"{name:24s}  NMI={score:.4f}  K={k}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
