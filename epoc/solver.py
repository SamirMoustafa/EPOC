"""
EPOC: Exact Parallel Online Clustering.
=======================================

Parallel online mini-batch DP-Means. Points arrive in batches. The sequential
reference (``variant="online"``) assigns each point of a batch to its nearest
centroid and updates that centroid before the next point (MacQueen). After the
batch it opens at most one new centroid: the point farthest from the updated
codebook, if its squared distance exceeds ``lambda_`` (delayed creation,
Dinari & Freifeld, UAI 2022).

Variants (``MiniBatchPDCDPMeans(variant=...)``):

  - ``"online"``: the sequential reference trajectory.
  - ``"epoc"``: EPOC. Labels a batch in parallel against a frozen snapshot,
    verifies each label against reconstructed prefix states, and repairs the
    earliest mismatch. Centroids are bit-identical to ``"online"`` under a
    fixed floating-point configuration.
  - ``"gemm_epoc"``: GEMM-EPOC. Parallel-scan prefix states, BLAS/GEMM
    speculation, and rounding-aware certificates. Centroids equal ``"online"``
    up to floating-point rounding.
  - ``"speculate_only"``: ablation ("NoRepair"). EPOC without verify/repair.
    It does not reproduce ``"online"`` in general.

Paper: "EPOC: Exact Parallel Online Clustering", KDD 2027,
https://doi.org/10.1145/3862868.3871120
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from tqdm import tqdm

from ._solver_cpp import EPOCMiniBatchPDCDPMeans as _CppEPOCEngine
from ._solver_cpp import GemmEPOCMiniBatchPDCDPMeans as _CppGemmEPOCEngine
from ._solver_cpp import OnlineMiniBatchPDCDPMeans as _CppOnlineEngine

MiniBatchVariant = Literal["online", "epoc", "speculate_only", "gemm_epoc"]

# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


class BatchedInstance(Protocol):
    """Structural type describing the only inputs ``fit`` needs: an ordered
    sequence of batches (each a list of keys) and a feature vector per key. Any
    object exposing these attributes works."""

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
    """Hyperparameters for ``fit``. All values must be supplied by the caller;
    the solver defines no defaults except the variant."""

    lambda_: float
    """λ: squared-distance threshold for delayed cluster creation."""

    maximum_centroids: int
    """Hard cap on terminal codebook size K."""

    random_state: int
    """Seed for choosing the first centroid in batch B_1."""

    variant: MiniBatchVariant = "online"
    """Engine: ``online``, ``epoc``, ``gemm_epoc``, or ``speculate_only``."""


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
    """Run the selected variant with one partial_fit per batch B_t.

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
    """EPOC with verify/repair disabled: work-matched frozen-snapshot ablation."""
    return _CppEPOCEngine(lambda_, maximum_centroids, False)


_ENGINES = {"online": _CppOnlineEngine, "epoc": _CppEPOCEngine, "speculate_only": _make_speculate_only_engine, "gemm_epoc": _CppGemmEPOCEngine}


class MiniBatchPDCDPMeans:
    """Online / EPOC / GEMM-EPOC mini-batch DP-Means (C++ backend).

    Wraps the native ``_solver_cpp`` engine. The random generator stays in
    Python so the first-centroid pick matches NumPy's PCG64 exactly.

    ``variant`` selects the engine:

    - ``"online"`` (default): sequential within-batch assignment (MacQueen) plus
      delayed cluster creation. The reference trajectory.
    - ``"epoc"``: Exact Parallel Online Clustering. Bit-identical to ``online``
      under a fixed floating-point configuration.
    - ``"gemm_epoc"``: GEMM-EPOC. Parallel-scan prefix states, BLAS/GEMM
      speculation, and pruned delayed creation (``cpp/gemm_epoc_solver.cpp``).
      Centers equal ``online`` up to floating-point rounding (~1e-13 relative).
    - ``"speculate_only"``: work-matched frozen-snapshot ablation of EPOC
      (parallel round-0 labeling, replay, delayed creation; no verify/repair).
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
        """Repairs per processed batch. ``epoc``, ``speculate_only``, and
        ``gemm_epoc`` record this; ``online`` returns ``None``.
        ``speculate_only`` always records zeros (verify/repair skipped)."""
        return getattr(self._engine, "repair_history_", None)

    @property
    def certified_history_(self) -> list[float] | None:
        """Fraction of points per batch certified by the a priori drift bound
        (Proposition 4.12, Corollary 4.13) and hence exempt from verification.
        Only the ``epoc``, ``speculate_only``, and ``gemm_epoc`` engines record
        this; ``online`` returns ``None``."""
        return getattr(self._engine, "certified_history_", None)

    @property
    def load_history_(self) -> list[float] | None:
        """Per-batch load factor L = ln(1 + b / min_k n_k^0). L < 1 is the
        validity condition for the a priori drift bound (Proposition 4.12).
        Only ``epoc``, ``speculate_only``, and ``gemm_epoc`` record this."""
        return getattr(self._engine, "load_history_", None)

    @property
    def drift_history_(self) -> list[float] | None:
        """Per-batch a priori uniform drift bound Δ (Proposition 4.12).
        ``-1.0`` when the bound is invalid (L ≥ 1 or K = 1). Only ``epoc``,
        ``speculate_only``, and ``gemm_epoc`` record this."""
        return getattr(self._engine, "drift_history_", None)

    @property
    def eta_history_(self) -> list[float] | None:
        """Per-batch GEMM rounding bound η (Lemma 4.16). Zero on the
        naive-distance path (no BLAS). Only ``gemm_epoc`` records this;
        other variants return ``None``."""
        return getattr(self._engine, "eta_history_", None)
