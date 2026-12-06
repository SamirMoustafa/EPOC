"""
Parallel online mini-batch DP-Means.
====================================

Baseline (prior work). Dinari & Freifeld (UAI 2022) MiniBatch PDC-DP-Means
(Algorithm 5): frozen within-batch assignment, Eq. (4) center updates, and
delayed cluster creation (at most one new cluster per batch).

This repository adds:

  - A mini-batch instance format (``data.GroupedClusteringInstance``).
  - ``variant="minibatch"``: reimplementation of Dinari Algorithm 5.
  - ``variant="online"``: our reference algorithm — MacQueen-style sequential
    within-batch assignment + Dinari delayed creation (§1.3 of the extension note).
    Different assignment semantics than Algorithm 5, composed from prior ingredients.
  - ``variant="epoc"``: Exact Parallel Online Clustering parallelization — bit-
    identical to ``online`` (Theorems 3.3-3.4).
  - ``variant="speculate_only"``: work-matched frozen-snapshot ablation of
    EPOC (Round 0 + replay + creation, no verify/repair). Reviewer baseline.
  - ``variant="gemm_epoc"``: GEMM-EPOC — scan-based prefix states, GEMM
    speculation, and pruned delayed creation (§4.4-§4.6) — separate C++ engine;
    centers equal ``online`` up to floating-point rounding.

See ``docs/parallel-online-minibatch-extension.md`` for the full design and
``docs/literature_review/related-work.md`` for prior work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from tqdm import tqdm

from ._solver_cpp import DACEMeans as _CppDACEMeans
from ._solver_cpp import DdpNoparMeans as _CppDdpNopar
from ._solver_cpp import EPOCMiniBatchPDCDPMeans as _CppEPOCEngine
from ._solver_cpp import GemmEPOCMiniBatchPDCDPMeans as _CppGemmEPOCEngine
from ._solver_cpp import MaotaiDPMeans as _CppMaotaiDP
from ._solver_cpp import MinibatchSnapshotPDCDPMeans as _CppMinibatchEngine
from ._solver_cpp import OnlineMiniBatchPDCDPMeans as _CppOnlineEngine
from ._solver_cpp import ParallelDPMeans as _CppParallelDP

MiniBatchVariant = Literal["minibatch", "online", "epoc", "speculate_only", "gemm_epoc"]

# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


class BatchedInstance(Protocol):
    """Structural type describing the only inputs the solver needs: an ordered
    sequence of batches (each a list of keys) and a feature vector per key. Any
    object exposing these attributes works -- the solver does not depend on the
    data module."""

    batches: list[list[int]]
    features: dict[int, np.ndarray]


@dataclass
class SolutionStep:
    """Model state after processing batch `batch_index` (0-based)."""

    batch_index: int
    labels: dict[int, int]  # cluster id per key seen so far


@dataclass
class Solution:
    steps: list[SolutionStep]
    distortion: float  # final sum of squared distances


@dataclass
class MiniBatchPDCDPMeansConfig:
    """Hyperparameters for MiniBatch PDC-DP-Means. All values must be supplied
    by the caller; the solver defines no defaults."""

    lambda_: float
    """λ: squared-distance threshold for delayed cluster creation."""

    maximum_centroids: int
    """Hard cap on terminal codebook size K."""

    random_state: int
    """Seed for choosing the first centroid in batch B_1."""

    variant: MiniBatchVariant = "online"
    """Minibatch engine: ``online``/``epoc`` or ``minibatch`` (pip Alg. 5)."""


def _batch_features(instance: BatchedInstance, batch_index: int) -> tuple[list[int], np.ndarray]:
    keys = instance.batches[batch_index]
    features = np.array([instance.features[key] for key in keys])
    return keys, features


def _cumulative_keys(instance: BatchedInstance, through_batch: int) -> list[int]:
    keys: list[int] = []
    for batch_index in range(through_batch + 1):
        keys.extend(instance.batches[batch_index])
    return keys


def _distortion(instance: BatchedInstance, labels: dict[int, int], centroids: np.ndarray) -> float:
    total = 0.0
    for key, cluster_id in labels.items():
        diff = instance.features[key] - centroids[cluster_id]
        total += float(np.dot(diff, diff))
    return total


def fit(instance: BatchedInstance, config: MiniBatchPDCDPMeansConfig, *, verbose: bool = False) -> Solution:
    """Run MiniBatch PDC-DP-Means with one partial_fit per batch B_t.

    All hyperparameters are taken from ``config`` (supplied by the caller).
    When ``verbose`` is true, show a per-batch progress bar on stderr.
    """
    model = MiniBatchPDCDPMeans(lambda_=config.lambda_, maximum_centroids=config.maximum_centroids, random_state=config.random_state, variant=config.variant)
    steps: list[SolutionStep] = []
    batch_indices = range(len(instance.batches))
    if verbose:
        batch_indices = tqdm(batch_indices, desc=f"fit[{config.variant}]", unit="batch")

    for batch_index in batch_indices:
        _keys, batch_features = _batch_features(instance, batch_index)
        model.partial_fit(batch_features)

        cumulative_keys = _cumulative_keys(instance, batch_index)
        cumulative_features = np.array([instance.features[key] for key in cumulative_keys])
        predictions = model.predict(cumulative_features)
        labels = dict(zip(cumulative_keys, predictions.tolist(), strict=True))
        steps.append(SolutionStep(batch_index=batch_index, labels=labels))

    assert model.cluster_centers_ is not None
    final_labels = steps[-1].labels
    distortion = _distortion(instance, final_labels, model.cluster_centers_)
    return Solution(steps=steps, distortion=distortion)


# ===========================================================================
# C++ dispatcher (always uses the compiled extension)
# ===========================================================================


def _make_speculate_only_engine(lambda_: float, maximum_centroids: int):
    """EPOC with verify/repair disabled — work-matched frozen-snapshot baseline."""
    return _CppEPOCEngine(lambda_, maximum_centroids, False)


_ENGINES = {"online": _CppOnlineEngine, "epoc": _CppEPOCEngine, "speculate_only": _make_speculate_only_engine, "gemm_epoc": _CppGemmEPOCEngine, "minibatch": _CppMinibatchEngine}


class MiniBatchPDCDPMeans:
    """MiniBatch PDC-DP-Means (C++ backend).

    Wraps the native ``_solver_cpp`` engine.  random generator stays in Python so the
    first-centroid pick matches NumPy's PCG64 exactly.

    ``variant`` selects the engine:

    - ``"online"`` (default): sequential within-batch assignment + Dinari
      delayed creation (extension doc §1.3).
    - ``"epoc"``: Exact Parallel Online Clustering parallelization — bit-identical to
      ``online``.
    - ``"speculate_only"``: work-matched frozen-snapshot ablation of EPOC
      (parallel Round-0 labeling + replay + delayed creation; no verify/repair).
      Not Dinari Algorithm 5 (``"minibatch"``).
    - ``"gemm_epoc"``: GEMM-EPOC — parallel-scan prefix states, BLAS/GEMM
      speculation, and pruned delayed creation (extension doc §4.4-§4.6,
      ``cpp/gemm_epoc_solver.cpp``) — centers equal ``online`` up to
      floating-point rounding (~1e-13 relative).
    - ``"minibatch"``: frozen snapshot mini-batch (Dinari Algorithm 5); matches
      pip ``MiniBatchDPMeans``.
    """

    def __init__(self, *, lambda_: float, maximum_centroids: int, random_state: int = 0, _start_index: int | None = None, variant: MiniBatchVariant = "online") -> None:
        if variant not in _ENGINES:
            raise ValueError(f"variant must be one of {sorted(_ENGINES)}, got {variant!r}")

        self._generator = np.random.default_rng(random_state)
        self._start_index = _start_index
        self._first_batch = True
        self._engine = _ENGINES[variant](lambda_, maximum_centroids)

    def partial_fit(self, features: np.ndarray) -> None:
        if len(features) == 0:
            return
        if self._first_batch:
            start = self._start_index if self._start_index is not None else int(self._generator.integers(len(features)))
            self._engine.partial_fit(features, start)
            self._first_batch = False
        else:
            self._engine.partial_fit(features)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._engine.predict(features)

    @property
    def cluster_centers_(self) -> np.ndarray | None:
        return self._engine.cluster_centers_

    @property
    def repair_history_(self) -> list[int] | None:
        """Repairs per processed batch (docs §6.2). ``epoc``, ``speculate_only``,
        and ``gemm_epoc`` record this; other variants return ``None``.
        ``speculate_only`` always records zeros (verify/repair skipped)."""
        return getattr(self._engine, "repair_history_", None)

    @property
    def certified_history_(self) -> list[float] | None:
        """Fraction of points per batch certified by the a priori drift bound
        (docs Corollary 4.2) and hence exempt from verification. Only the
        ``epoc``, ``speculate_only``, and ``gemm_epoc`` engines record this;
        other variants return ``None``."""
        return getattr(self._engine, "certified_history_", None)

    @property
    def load_history_(self) -> list[float] | None:
        """Per-batch load factor L = ln(1 + b / min_k n_k^0). L < 1 is the
        validity condition for the a priori drift bound (Proposition 5.7 /
        docs §4.2). Only ``epoc``, ``speculate_only``, and ``gemm_epoc``
        record this."""
        return getattr(self._engine, "load_history_", None)

    @property
    def drift_history_(self) -> list[float] | None:
        """Per-batch a priori uniform drift bound Δ (Proposition 5.7 / docs
        §4.2). ``-1.0`` when the bound is invalid (L ≥ 1 or K = 1). Only
        ``epoc``, ``speculate_only``, and ``gemm_epoc`` record this."""
        return getattr(self._engine, "drift_history_", None)

    @property
    def eta_history_(self) -> list[float] | None:
        """Per-batch GEMM rounding bound η (Lemma 5.8 / docs Lemma 4.5).
        Zero on the naive-distance path (no BLAS). Only ``gemm_epoc``
        records this; other variants return ``None``."""
        return getattr(self._engine, "eta_history_", None)


# ---------------------------------------------------------------------------
# P-DP-Means (partition-and-parallel batch solver)
# ---------------------------------------------------------------------------


def fit_parallel_dp(train_x: np.ndarray, *, lambda_: float, max_iter: int = 100, num_threads: int = 0) -> np.ndarray:
    """Run P-DP-Means (Pan et al. 2013 OCC DP-Means) via C++ engine.

    Dinari & Freifeld (2022) call Pan et al.'s optimistic-concurrency
    parallelization of DP-Means ``P-DP-Means``. This is a **batch**
    algorithm (all data at once), not a streaming mini-batch solver. It
    replaces the paper_code ``parallel_dp`` path that used
    ``multiprocessing.Process`` and deadlocked after rpy2.

    Args:
        train_x: ``(N, D)`` float64 array.
        lambda_: Squared-distance threshold (``delta`` in the paper).
        max_iter: Maximum outer iterations.
        num_threads: OpenMP threads (0 → ``omp_get_max_threads()``).

    Returns:
        ``(K, D)`` cluster centres.
    """
    train_x = np.asarray(train_x, dtype=np.float64, order="C")
    return _CppParallelDP().fit(train_x, lambda_, max_iter, num_threads)


# ---------------------------------------------------------------------------
# DACE (Jiang et al. 2017) — Annoy/LSH-style partition + per-chunk DP-Means
# ---------------------------------------------------------------------------


def fit_dace(train_x: np.ndarray, *, lambda_: float, num_partitions: int, subroutine: str, num_threads: int = 0, max_iter: int = -1, seed: int = -1) -> np.ndarray:
    """Run DACE (Jiang et al., Bioinformatics 2017) via C++ engine.

    DACE = scalable DP-means algorithm for clustering extremely large
    (sequence) data: partition into spatially coherent chunks, run a
    DP-Means subroutine per chunk, and stack centres. Builds an Annoy
    spatial index, greedily partitions into ``num_partitions`` chunks,
    runs the subroutine in parallel (OpenMP), and vertically stacks
    centres.

    Args:
        train_x: ``(N, D)`` float64 array.
        lambda_: Squared-distance threshold (``delta``).
        num_partitions: Number of spatial partitions.
        subroutine: ``"maotai"`` (sequential DP-Means, used by ``dace``)
            or ``"sklearn"`` (Lloyd-style DP-Means, used by
            ``dace_pdc_dp_means``).
        num_threads: OpenMP threads (0 → ``omp_get_max_threads()``).
        max_iter: Max iterations per chunk (-1 → default: 1234 for maotai,
            500 for sklearn).
        seed: Random seed for sklearn k-means++ init (-1 → random).

    Returns:
        ``(K_total, D)`` cluster centres.
    """
    train_x = np.asarray(train_x, dtype=np.float64, order="C")
    return _CppDACEMeans().fit(train_x, lambda_, num_partitions, subroutine, num_threads, max_iter, seed)


# ---------------------------------------------------------------------------
# DC-DP-Means (ddp_nopar) — farthest-point, ≤1 new cluster per iteration
# ---------------------------------------------------------------------------


def fit_ddp_nopar(train_x: np.ndarray, *, lambda_: float, max_iter: int = 400) -> np.ndarray:
    """Run DC-DP-Means (ddp_nopar) via C++ engine.

    Ports the paper_code ``ddp_nopar``: farthest-point cluster creation
    (≤1 per iteration), Euclidean-distance objective, convergence at
    ``|Δobj|/(d·N) < 3e-5``.

    Args:
        train_x: ``(N, D)`` float64 array.
        lambda_: Squared-distance threshold (``delta``).
        max_iter: Maximum iterations (default 400).

    Returns:
        ``(K, D)`` cluster centres.
    """
    train_x = np.asarray(train_x, dtype=np.float64, order="C")
    return _CppDdpNopar().fit(train_x, lambda_, max_iter)


# ---------------------------------------------------------------------------
# maotai DP-Means — sequential, with permute_order
# ---------------------------------------------------------------------------


def fit_maotai_dp(train_x: np.ndarray, *, lambda_: float, max_iter: int = 100, permute_order: bool = True, seed: int = 0) -> np.ndarray:
    """Run maotai-style sequential DP-Means via C++ engine.

    Ports the R ``maotai::dpmeans`` algorithm: sequential point-by-point
    assignment with mid-iteration cluster creation, optional Fisher-Yates
    point-order shuffle per iteration, and convergence on absolute
    objective change < 1e-6.

    Args:
        train_x: ``(N, D)`` float64 array.
        lambda_: Squared-distance threshold.
        max_iter: Maximum iterations (default 100).
        permute_order: Shuffle point order each iteration (default True).
        seed: Random seed for permute_order (-1 → random).

    Returns:
        ``(K, D)`` cluster centres.
    """
    train_x = np.asarray(train_x, dtype=np.float64, order="C")
    return _CppMaotaiDP().fit(train_x, lambda_, max_iter, permute_order, seed)
