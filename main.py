"""
Project entry point.
=====================

Run from the project root directory:
    python main.py          -> formulate a problem instance and plot it (no solver)
    python main.py solve    -> fit minibatch engines; write GIF/PNG under plot/

With uv:
    uv sync
    uv run python main.py
    uv run python main.py solve

Default ``gauss_2d_small`` (N=250, K=5, batch_size=42, λ=3): Online recovers the
true K with NMI=1, while MiniBatch PDC-DP under-clusters (K=3, NMI≈0.68).

When Online succeeds and MiniBatch PDC-DP fails
-----------------------------------------------
Both engines create at most one new center per batch. The gap appears when:

  * Batches are large relative to K (here ~42 points / 5 modes), so each batch
    mixes several true clusters.
  * ``online`` assigns MacQueen-style (sequential assign-then-update within the
    batch), so centers track the mixture before the delayed creation step and
    the farthest-point open lands on a true mode.
  * ``minibatch`` freezes centers for the whole batch (Dinari Alg. 5 snapshot
    assignment). Points from several modes pull the same center toward a blend;
    creation then opens the wrong locus (or fails to open a needed mode), so
    terminal K and NMI collapse even under the same λ / batching / seed.
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from data import GroupedClusteringInstance
from datasets import list_datasets, load_dataset
from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeansConfig, MiniBatchVariant, Solution, fit
from visualization import visualize, visualize_batches_gif, visualize_solution_gif

LAMBDA = 3.0
MAX_CENTROIDS = 64
RANDOM_STATE = 42
MINIBATCH_VARIANTS: tuple[MiniBatchVariant, ...] = ("minibatch", "online", "epoc", "gemm_epoc")

# Paper / table display names (variant key → title used in plots and logs).
VARIANT_DISPLAY_NAME: dict[MiniBatchVariant, str] = {"minibatch": "MiniBatch PDC-DP", "online": "Online", "epoc": "EPOC", "gemm_epoc": "GEMM-EPOC"}

DEFAULT_DATASET = "gauss_2d_small"
DEFAULT_TRAIN_FRACTION = 1.0
DEFAULT_BATCH_SIZE = 42


def _predicted_labels(instance: GroupedClusteringInstance, solution: Solution) -> np.ndarray:
    final_labels = solution.steps[-1].labels
    keys = list(instance.features.keys())
    return np.array([final_labels[key] for key in keys], dtype=np.int64)


def _ground_truth_labels(instance: GroupedClusteringInstance) -> np.ndarray:
    keys = list(instance.features.keys())
    return np.array([instance.ground_truth[key] for key in keys], dtype=np.int64)


def _normalized_mutual_information(instance: GroupedClusteringInstance, solution: Solution) -> float:
    """NMI(pred, gt) on the training split, as in np-speed-comparison-gauss.ipynb."""
    return float(normalized_mutual_info_score(_ground_truth_labels(instance), _predicted_labels(instance, solution)))


def _print_solution_header(method: str) -> None:
    print(f"\n=== Solution ({method}) ===", flush=True)


def _print_solution_stats(instance: GroupedClusteringInstance, solution: Solution, *, lambda_: float, maximum_centroids: int) -> None:
    number_of_centroids = len(set(solution.steps[-1].labels.values()))
    print(f"observations          : {len(instance.features)}", flush=True)
    print(f"batches processed     : {len(instance.batches)}", flush=True)
    print(f"lambda                : {lambda_}", flush=True)
    print(f"maximum centroids     : {maximum_centroids}", flush=True)
    print(f"terminal centroids    : {number_of_centroids}", flush=True)
    print(f"NMI                   : {_normalized_mutual_information(instance, solution):.4f}", flush=True)


def _load_instance(dataset_name: str, *, train_fraction: float, batch_size: int) -> GroupedClusteringInstance:
    print(f"Loading {dataset_name} (train_fraction={train_fraction}, batch_size={batch_size}) ...", flush=True)
    ds = load_dataset(dataset_name, train_fraction=train_fraction, batch_size=batch_size)
    instance = ds.instance
    print(f"Loaded {len(instance.features)} points in {len(instance.batches)} batches", flush=True)
    return instance


def run_instance(dataset_name: str, *, train_fraction: float, batch_size: int) -> None:
    """Formulate a problem instance and plot it (no solution computed)."""
    instance = _load_instance(dataset_name, train_fraction=train_fraction, batch_size=batch_size)
    print("=== Problem instance (no solution computed) ===", flush=True)
    print(f"dataset                : {dataset_name}", flush=True)
    print(f"total observations     : {len(instance.features)}", flush=True)
    print(f"ground-truth clusters  : {len(set(instance.ground_truth.values()))}", flush=True)
    print(f"batches                : count={len(instance.batches)}, sizes={[len(batch) for batch in instance.batches]} (batch size={instance.batch_size})", flush=True)
    visualize(instance)
    visualize_batches_gif(instance)


def _solve_minibatch(instance: GroupedClusteringInstance, variant: MiniBatchVariant) -> None:
    method_name = VARIANT_DISPLAY_NAME[variant]
    config = MiniBatchPDCDPMeansConfig(lambda_=LAMBDA, maximum_centroids=MAX_CENTROIDS, random_state=RANDOM_STATE, variant=variant)
    print(f"\nFitting {method_name} ...", flush=True)
    solution = fit(instance, config, verbose=True)
    _print_solution_header(method_name)
    _print_solution_stats(instance, solution, lambda_=LAMBDA, maximum_centroids=MAX_CENTROIDS)
    visualize_solution_gif(instance, solution, method=method_name, save_gif=True)


def run_solve(dataset_name: str, *, train_fraction: float, batch_size: int) -> None:
    """Fit minibatch C++ engines on the instance and write one GIF + PNG per variant."""
    instance = _load_instance(dataset_name, train_fraction=train_fraction, batch_size=batch_size)
    print("=== Fitting minibatch C++ engines ===", flush=True)
    print(f"dataset: {dataset_name}", flush=True)
    print(f"engines: {', '.join(VARIANT_DISPLAY_NAME[v] for v in MINIBATCH_VARIANTS)}", flush=True)

    for variant in MINIBATCH_VARIANTS:
        _solve_minibatch(instance, variant)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Project entry point — formulate and/or solve a clustering instance")
    p.add_argument("--dataset", default=DEFAULT_DATASET, choices=list_datasets(), help=f"benchmark name (default: {DEFAULT_DATASET})")
    p.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION, help=f"fraction of the training split to keep (default: {DEFAULT_TRAIN_FRACTION})")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help=f"mini-batch size (default: {DEFAULT_BATCH_SIZE})")
    p.add_argument("mode", nargs="?", choices=("solve"), default=None, help="'solve' to fit minibatch engines")
    args = p.parse_args()
    if args.mode == "solve":
        run_solve(args.dataset, train_fraction=args.train_fraction, batch_size=args.batch_size)
    else:
        run_instance(args.dataset, train_fraction=args.train_fraction, batch_size=args.batch_size)
