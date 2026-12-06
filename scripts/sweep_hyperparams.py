#!/usr/bin/env python3
"""Two-stage Optuna search: TPE (joint) then CMA-ES (lambda only), then test NMI.

Each stage stops at --stage-timeout-hours (default 3) or --stage-trial-cap
(default 100).
Lambda methods also stop at --method-timeout-hours (default 10) wall clock.
If stage 1 has no completed trials → NO RESULT (no NaN).
If stage 2 has no completed trials → keep stage 1, then run the test seeds.

  uv run python scripts/sweep_hyperparams.py --dataset mnist \\
      --methods online minibatch_pdc_dp_means \\
      > logs/main/datasets/mnist.txt 2>&1
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# One BLAS thread per Optuna worker; parallelism is across trials (--n-jobs).
# Force (not setdefault): callers often export OMP_NUM_THREADS>1.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import optuna
from optuna.samplers import CmaEsSampler, TPESampler
from prettytable import PrettyTable

REPO = Path(__file__).resolve().parents[1]
# scripts/ before REPO so we never shadow with a stale root run_experiments.py
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
from run_experiments import METHOD_NAMES
from run_experiments import _run_method_impl as run_method_impl

from datasets import get_config, list_datasets, load_dataset

BATCH_SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
MAXIMUM_CENTROIDS = [32, 64, 128, 256, 512]
MAX_ITERATIONS = [50, 100]
DEFAULT_STAGE_TRIAL_CAP = 100
DEFAULT_STAGE_TIMEOUT_HOURS = 3.0
DEFAULT_METHOD_TIMEOUT_HOURS = 10.0
DEFAULT_TEST_SEEDS = tuple(range(10))


@dataclass(frozen=True)
class MethodSpecification:
    """Which hyperparameters a method searches. Add a row to METHOD_SPECIFICATIONS to extend."""

    has_lambda: bool = True
    has_batch_size: bool = False
    has_maximum_centroids: bool = False
    has_max_iterations: bool = False
    n_init: int = 10
    default_max_iterations: int = 100
    default_maximum_centroids: int = 64


# Order matches docs/manuscript/5.methodology.tex Table baselines.
METHOD_SPECIFICATIONS: dict[str, MethodSpecification] = {
    "kmeans": MethodSpecification(has_lambda=False, has_max_iterations=True, n_init=10),
    "minibatch_kmeans": MethodSpecification(has_lambda=False, has_batch_size=True, has_max_iterations=True, n_init=5, default_max_iterations=50),
    "dp_means": MethodSpecification(has_max_iterations=True),
    "dc_dp_means": MethodSpecification(has_max_iterations=True),
    "p_dp_means": MethodSpecification(default_max_iterations=3),
    "pdc_dp_means": MethodSpecification(has_max_iterations=True, n_init=5),
    "dace": MethodSpecification(),
    "dace_pdc_dp_means": MethodSpecification(),
    "minibatch_pdc_dp_means": MethodSpecification(has_batch_size=True, has_max_iterations=True, n_init=1),
    "online": MethodSpecification(has_batch_size=True, has_maximum_centroids=True),
    "gemm_epoc": MethodSpecification(has_batch_size=True, has_maximum_centroids=True),
    # Ablation (not in the main table); keep after manuscript methods.
    "epoc": MethodSpecification(has_batch_size=True, has_maximum_centroids=True),
}
DEFAULT_METHODS = tuple(method for method in METHOD_NAMES if method in METHOD_SPECIFICATIONS)


@dataclass
class SearchConfiguration:
    dataset: str
    methods: list[str]
    data_seed: int
    n_clusters: int
    lambda_lo: float = 1e-6
    lambda_hi: float = 1e6
    stage_timeout_seconds: float = DEFAULT_STAGE_TIMEOUT_HOURS * 3600
    method_timeout_seconds: float = DEFAULT_METHOD_TIMEOUT_HOURS * 3600
    stage_trial_cap: int = DEFAULT_STAGE_TRIAL_CAP
    n_jobs: int = 10
    lambda_refine_factor: float = 10.0
    train_fraction: float = 1.0
    tune_seed: int = 42
    test_seeds: list[int] = field(default_factory=lambda: list(DEFAULT_TEST_SEEDS))


@dataclass
class MethodResult:
    method: str
    ok: bool
    reason: str | None = None
    chosen_stage: str | None = None
    validation_nmi: float | None = None
    lambda_: float | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    n_clusters_found: int | None = None
    stage1_n_complete: int = 0
    stage2_n_complete: int = 0
    stage1_validation_nmi: float | None = None
    stage2_validation_nmi: float | None = None
    test_nmi_mean: float | None = None
    test_nmi_std: float | None = None
    test_k_mean: float | None = None
    test_k_std: float | None = None
    elapsed_mean_ms: float | None = None
    elapsed_std_ms: float | None = None
    wall_seconds: float = 0.0


def completed_trials(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None]


def best_completed_trial(study: optuna.Study) -> optuna.trial.FrozenTrial | None:
    done = completed_trials(study)
    return max(done, key=lambda trial: float(trial.value)) if done else None


class EvaluationSession:
    """Caches dataset loads and scores a parameter dict on validation or test."""

    def __init__(self, configuration: SearchConfiguration):
        self.configuration = configuration
        self.dataset_by_batch_size: dict[int, Any] = {}

    def load_dataset(self, batch_size: int):
        batch_size = int(batch_size)
        if batch_size not in self.dataset_by_batch_size:
            self.dataset_by_batch_size[batch_size] = load_dataset(self.configuration.dataset, seed=self.configuration.data_seed, batch_size=batch_size, train_fraction=self.configuration.train_fraction, subsample_seed=42)
        return self.dataset_by_batch_size[batch_size]

    def evaluate(self, method: str, parameters: dict[str, Any], *, seed: int, split: str) -> tuple[float, int]:
        batch_size = int(parameters.get("batch_size", 1024))
        args = argparse.Namespace(
            data_seed=self.configuration.data_seed,
            random_state=int(seed),
            lambda_=float(parameters.get("lambda_", 1.0)),
            n_clusters=self.configuration.n_clusters,
            max_iter=int(parameters.get("max_iter", 100)),
            n_init=int(parameters.get("n_init", 10)),
            batch_size=batch_size,
            processes=1,
            maximum_centroids=int(parameters.get("maximum_centroids", 64)),
            permute_order=True,
            train_fraction=self.configuration.train_fraction,
        )
        return run_method_impl(method, self.load_dataset(batch_size), args, eval_split=split)


def sample_joint_parameters(trial: optuna.Trial, specification: MethodSpecification, configuration: SearchConfiguration) -> dict[str, Any]:
    parameters: dict[str, Any] = {"lambda_": 1.0, "batch_size": 1024, "maximum_centroids": specification.default_maximum_centroids, "max_iter": specification.default_max_iterations, "n_init": specification.n_init}
    if specification.has_lambda:
        parameters["lambda_"] = trial.suggest_float("lambda_", configuration.lambda_lo, configuration.lambda_hi, log=True)
    if specification.has_batch_size:
        parameters["batch_size"] = trial.suggest_categorical("batch_size", BATCH_SIZES)
    if specification.has_maximum_centroids:
        parameters["maximum_centroids"] = trial.suggest_categorical("maximum_centroids", MAXIMUM_CENTROIDS)
    if specification.has_max_iterations:
        parameters["max_iter"] = trial.suggest_categorical("max_iter", MAX_ITERATIONS)
    return parameters


def freeze_parameters(specification: MethodSpecification, sampled: dict[str, Any]) -> dict[str, Any]:
    return {
        "lambda_": float(sampled.get("lambda_", 1.0)),
        "batch_size": int(sampled.get("batch_size", 1024)),
        "maximum_centroids": int(sampled.get("maximum_centroids", specification.default_maximum_centroids)),
        "max_iter": int(sampled.get("max_iter", specification.default_max_iterations)),
        "n_init": specification.n_init,
    }


def discrete_joint_grid(specification: MethodSpecification) -> dict[str, list[Any]]:
    """Categorical-only stage-1 grid. Empty when there is nothing discrete to search."""
    grid: dict[str, list[Any]] = {}
    if specification.has_batch_size:
        grid["batch_size"] = list(BATCH_SIZES)
    if specification.has_maximum_centroids:
        grid["maximum_centroids"] = list(MAXIMUM_CENTROIDS)
    if specification.has_max_iterations:
        grid["max_iter"] = list(MAX_ITERATIONS)
    return grid


def joint_stage_budget(specification: MethodSpecification, configuration: SearchConfiguration) -> tuple[Any, int, float, str]:
    """Pick sampler + trial/timeout budget so tiny spaces are not re-searched for hours.

    Continuous lambda → TPE with full timeout.
    Discrete-only → GridSampler with exactly |grid| trials (e.g. kmeans: 2).
    No searchable knobs → a single default evaluation.
    """
    if specification.has_lambda:
        return (TPESampler(seed=0), configuration.stage_trial_cap, configuration.stage_timeout_seconds, "TPE (continuous lambda)")

    grid = discrete_joint_grid(specification)
    if not grid:
        return TPESampler(seed=0), 1, configuration.stage_timeout_seconds, "single default (no searchable knobs)"

    from math import prod

    n_configs = prod(len(values) for values in grid.values())
    return (optuna.samplers.GridSampler(grid), int(n_configs), configuration.stage_timeout_seconds, f"GridSampler ({n_configs} discrete configs)")


def run_optimization_stage(stage_name: str, objective, sampler, configuration: SearchConfiguration, *, trial_cap: int | None = None, timeout_seconds: float | None = None, enqueue: dict | None = None):
    trial_cap = configuration.stage_trial_cap if trial_cap is None else trial_cap
    timeout_seconds = configuration.stage_timeout_seconds if timeout_seconds is None else timeout_seconds
    n_jobs = max(1, int(configuration.n_jobs))
    hours = timeout_seconds / 3600
    print(f"\n--- {stage_name} (timeout={hours:g}h, trial_cap={trial_cap}, n_jobs={n_jobs}) ---", flush=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    if enqueue:
        study.enqueue_trial(enqueue)
    started = time.monotonic()
    study.optimize(objective, n_trials=trial_cap, timeout=timeout_seconds, n_jobs=n_jobs)
    trial = best_completed_trial(study)
    n_complete = len(completed_trials(study))
    elapsed = time.monotonic() - started
    if trial is None:
        print(f"{stage_name}: 0 completed trials (wall={elapsed:.1f}s)", flush=True)
        return None, n_complete
    print(f"{stage_name} BEST validation_nmi={trial.value:.6f} {trial.params} K={trial.user_attrs.get('K')} (completed={n_complete}, wall={elapsed:.1f}s)", flush=True)
    return trial, n_complete


def run_method(method: str, configuration: SearchConfiguration, session: EvaluationSession) -> MethodResult:
    specification = METHOD_SPECIFICATIONS.get(method)
    if specification is None:
        return MethodResult(method, False, reason=f"add {method!r} to METHOD_SPECIFICATIONS")

    print(f"\n{'=' * 72}\nMETHOD={method}  dataset={configuration.dataset}\n{'=' * 72}", flush=True)
    started = time.monotonic()

    def remaining_seconds() -> float:
        if not specification.has_lambda:
            return configuration.stage_timeout_seconds
        return max(0.0, configuration.method_timeout_seconds - (time.monotonic() - started))

    def stage_timeout_budget() -> float:
        return min(configuration.stage_timeout_seconds, remaining_seconds())

    def joint_objective(trial: optuna.Trial) -> float:
        parameters = sample_joint_parameters(trial, specification, configuration)
        try:
            nmi, n_clusters_found = session.evaluate(method, parameters, seed=configuration.tune_seed, split="val")
        except Exception as exc:
            print(f"  [stage1 trial {trial.number}] FAILED: {exc}", flush=True)
            raise optuna.TrialPruned() from exc
        trial.set_user_attr("K", int(n_clusters_found))
        print(f"  [stage1 trial {trial.number}] {parameters} -> NMI={nmi:.4f} K={n_clusters_found}", flush=True)
        return float(nmi)

    sampler, trial_cap, _, plan = joint_stage_budget(specification, configuration)
    print(f"Stage 1 plan: {plan}", flush=True)
    if specification.has_lambda:
        print(f"Method wall budget: {configuration.method_timeout_seconds / 3600:g}h", flush=True)
    stage1_timeout = stage_timeout_budget()
    if stage1_timeout <= 0:
        return MethodResult(method, False, reason="method timeout before stage 1", wall_seconds=time.monotonic() - started)
    stage1_trial, stage1_n_complete = run_optimization_stage(
        "Stage 1 joint",
        joint_objective,
        sampler,
        configuration,
        trial_cap=trial_cap,
        timeout_seconds=stage1_timeout,
    )
    if stage1_trial is None:
        return MethodResult(method, False, reason="stage 1 had 0 completed trials", stage1_n_complete=stage1_n_complete, wall_seconds=time.monotonic() - started)

    fixed_parameters = freeze_parameters(specification, stage1_trial.params)
    stage2_trial, stage2_n_complete, stage2_validation_nmi = None, 0, None

    if specification.has_lambda:
        stage1_lambda = float(fixed_parameters["lambda_"])
        lambda_lo = max(configuration.lambda_lo, stage1_lambda / configuration.lambda_refine_factor)
        lambda_hi = min(configuration.lambda_hi, stage1_lambda * configuration.lambda_refine_factor)
        if lambda_lo >= lambda_hi:
            lambda_lo, lambda_hi = configuration.lambda_lo, configuration.lambda_hi
        print(f"Stage 2 lambda band [{lambda_lo:g}, {lambda_hi:g}]", flush=True)

        def lambda_objective(trial: optuna.Trial) -> float:
            parameters = {**fixed_parameters, "lambda_": trial.suggest_float("lambda_", lambda_lo, lambda_hi, log=True)}
            try:
                nmi, n_clusters_found = session.evaluate(method, parameters, seed=configuration.tune_seed, split="val")
            except Exception as exc:
                print(f"  [stage2 trial {trial.number}] FAILED: {exc}", flush=True)
                raise optuna.TrialPruned() from exc
            trial.set_user_attr("K", int(n_clusters_found))
            print(f"  [stage2 trial {trial.number}] lambda={parameters['lambda_']:.6g} -> NMI={nmi:.4f} K={n_clusters_found}", flush=True)
            return float(nmi)

        stage2_timeout = stage_timeout_budget()
        if stage2_timeout <= 0:
            print("Method timeout before stage 2 — keeping stage 1 best", flush=True)
        else:
            stage2_trial, stage2_n_complete = run_optimization_stage(
                "Stage 2 CMA-ES lambda-only",
                lambda_objective,
                CmaEsSampler(seed=1, warn_independent_sampling=False),
                configuration,
                timeout_seconds=stage2_timeout,
                enqueue={"lambda_": stage1_lambda},
            )
            if stage2_trial is None:
                print("Stage 2 empty — keeping stage 1 best", flush=True)
            else:
                stage2_validation_nmi = float(stage2_trial.value)

    if stage2_trial is not None and float(stage2_trial.value) >= float(stage1_trial.value):
        chosen_stage = "stage2"
        validation_nmi = float(stage2_trial.value)
        n_clusters_found = int(stage2_trial.user_attrs.get("K", -1))
        parameters = {**fixed_parameters, "lambda_": float(stage2_trial.params["lambda_"])}
    else:
        chosen_stage = "stage1"
        validation_nmi = float(stage1_trial.value)
        n_clusters_found = int(stage1_trial.user_attrs.get("K", -1))
        parameters = fixed_parameters

    print(f"\n=== CHOSEN {chosen_stage} validation_nmi={validation_nmi:.6f} {parameters} K={n_clusters_found} ===", flush=True)
    print("\n=== TEST (ten seeds) ===", flush=True)
    test_scores: list[float] = []
    test_cluster_counts: list[int] = []
    test_elapsed_ms: list[float] = []
    for seed in configuration.test_seeds:
        t0 = time.monotonic()
        nmi, clusters = session.evaluate(method, parameters, seed=seed, split="test")
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        test_scores.append(nmi)
        test_cluster_counts.append(clusters)
        test_elapsed_ms.append(elapsed_ms)
        print(f"  seed={seed} NMI={nmi:.4f} K={clusters} ({elapsed_ms:.0f}ms)", flush=True)

    def mean_std(values: list[float]) -> tuple[float, float]:
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        return mean, std

    test_nmi_mean, test_nmi_std = mean_std(test_scores)
    test_k_mean, test_k_std = mean_std([float(k) for k in test_cluster_counts])
    elapsed_mean_ms, elapsed_std_ms = mean_std(test_elapsed_ms)

    return MethodResult(
        method=method,
        ok=True,
        chosen_stage=chosen_stage,
        validation_nmi=validation_nmi,
        lambda_=float(parameters["lambda_"]) if specification.has_lambda else None,
        parameters=parameters,
        n_clusters_found=n_clusters_found,
        stage1_n_complete=stage1_n_complete,
        stage2_n_complete=stage2_n_complete,
        stage1_validation_nmi=float(stage1_trial.value),
        stage2_validation_nmi=stage2_validation_nmi,
        test_nmi_mean=test_nmi_mean,
        test_nmi_std=test_nmi_std,
        test_k_mean=test_k_mean,
        test_k_std=test_k_std,
        elapsed_mean_ms=round(elapsed_mean_ms, 1),
        elapsed_std_ms=round(elapsed_std_ms, 1),
        wall_seconds=time.monotonic() - started,
    )


def format_mean_std(mean: float | None, std: float | None, precision: int) -> str:
    if mean is None or std is None:
        return ""
    return f"{mean:.{precision}f}+-{std:.{precision}f}"


def result_table_row(result: MethodResult) -> dict[str, Any]:
    specification = METHOD_SPECIFICATIONS[result.method]
    parameters = result.parameters
    row: dict[str, Any] = {"nmi_mean": result.test_nmi_mean, "nmi_std": result.test_nmi_std, "k_mean": result.test_k_mean, "k_std": result.test_k_std, "elapsed_mean_ms": result.elapsed_mean_ms, "elapsed_std_ms": result.elapsed_std_ms}
    if specification.has_lambda and result.lambda_ is not None:
        row["lambda_"] = result.lambda_
    if specification.has_batch_size:
        row["batch_size"] = parameters.get("batch_size", "")
    if result.method not in ("online", "epoc", "gemm_epoc"):
        row["max_iter"] = parameters.get("max_iter", "")
        row["n_init"] = parameters.get("n_init", "")
    if result.method in ("p_dp_means", "dace", "dace_pdc_dp_means"):
        row["processes"] = 4 if result.method.startswith("dace") else 1
    if specification.has_maximum_centroids:
        row["maximum_centroids"] = parameters.get("maximum_centroids", "")
    if result.method == "dp_means":
        row["permute_order"] = True
    return row


def print_summary(results: list[MethodResult]) -> None:
    failed = [result for result in results if not result.ok]
    ok_results = [result for result in results if result.ok]
    for result in failed:
        print(f"NO RESULT  {result.method}: {result.reason}", flush=True)

    table = PrettyTable()
    table.field_names = ["Method", "NMI", "K", "lambda", "batch", "max_iter", "n_init", "processes", "max_centroids", "permute", "time(ms)"]
    table.align["Method"] = "l"
    for column in table.field_names[1:]:
        table.align[column] = "r"

    for result in ok_results:
        row = result_table_row(result)
        lambda_cell = f"{row['lambda_']:g}" if "lambda_" in row else ""
        cells = [
            result.method,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list_datasets())
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        choices=list(METHOD_SPECIFICATIONS),
        metavar="METHOD",
    )
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--stage-timeout-hours", type=float, default=DEFAULT_STAGE_TIMEOUT_HOURS)
    parser.add_argument("--method-timeout-hours", type=float, default=DEFAULT_METHOD_TIMEOUT_HOURS)
    parser.add_argument("--stage-trial-cap", type=int, default=DEFAULT_STAGE_TRIAL_CAP, metavar="N")
    parser.add_argument("--n-jobs", type=int, default=10, help="parallel Optuna trial workers (ThreadPool)")
    parser.add_argument("--lambda-lo", type=float, default=1e-6)
    parser.add_argument("--lambda-hi", type=float, default=1e6)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--random-states", type=int, nargs="+", default=list(DEFAULT_TEST_SEEDS), metavar="RS")
    args = parser.parse_args(argv)

    if args.stage_trial_cap < 1:
        parser.error("--stage-trial-cap must be at least 1")
    if args.stage_timeout_hours <= 0:
        parser.error("--stage-timeout-hours must be positive")
    if args.method_timeout_hours <= 0:
        parser.error("--method-timeout-hours must be positive")
    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be in (0, 1]")
    if args.lambda_lo <= 0 or args.lambda_hi <= args.lambda_lo:
        parser.error("--lambda bounds must satisfy 0 < --lambda-lo < --lambda-hi")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dataset_config = get_config(args.dataset)
    configuration = SearchConfiguration(
        dataset=args.dataset,
        methods=list(args.methods),
        data_seed=args.data_seed if args.data_seed is not None else dataset_config.data_seed,
        n_clusters=dataset_config.n_clusters,
        lambda_lo=args.lambda_lo,
        lambda_hi=args.lambda_hi,
        stage_timeout_seconds=args.stage_timeout_hours * 3600,
        method_timeout_seconds=args.method_timeout_hours * 3600,
        stage_trial_cap=args.stage_trial_cap,
        n_jobs=args.n_jobs,
        train_fraction=args.train_fraction,
        test_seeds=list(args.random_states),
    )
    session = EvaluationSession(configuration)
    results = [run_method(method, configuration, session) for method in configuration.methods]
    print_summary(results)
    return 0 if all(result.ok for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
