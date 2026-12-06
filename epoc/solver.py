"""
EPOC: Exact Parallel Online Clustering.
=======================================

Parallel online mini-batch DP-Means. Points arrive in batches. The sequential
algorithm that EPOC parallelizes assigns each point of a batch to its nearest
centroid and updates that centroid before the next point (MacQueen). After the
batch it opens at most one new centroid: the point farthest from the updated
codebook, if its squared distance exceeds ``lambda_`` (delayed creation,
Dinari & Freifeld, UAI 2022). Each assignment depends on all earlier ones, so a
batch cannot be labeled in parallel directly. The distance is the squared
Euclidean distance by default; ``metric`` selects another (see ``metrics.py``).

This package implements GEMM-EPOC. It labels a batch in parallel against a
frozen snapshot, with distances from one BLAS matrix multiplication. It
certifies the labels that provably cannot change, verifies the rest against
lazily reconstructed prefix states, and repairs the earliest mismatch. The
centroids equal the sequential trajectory up to floating-point rounding.

Paper: "EPOC: Exact Parallel Online Clustering", KDD 2027,
https://doi.org/10.1145/3862868.3871120
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from tqdm import tqdm

from ._solver_cpp import GemmEPOCEngine as _CppEngine
from .metrics import Metric, get_metric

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
    distortion: float  # final sum of distances to the assigned centroids, in the units of lambda_


@dataclass
class EPOCConfig:
    """Hyperparameters for ``fit``. The caller supplies all values except ``metric``."""

    lambda_: float
    """λ: distance threshold for delayed cluster creation, in the units of ``metric``."""

    maximum_centroids: int
    """Hard cap on terminal codebook size K."""

    random_state: int
    """Seed for choosing the first centroid in batch B_1."""

    metric: str = "euclidean"
    """Distance behind λ: ``"euclidean"`` (squared distance) or ``"cosine"``; see ``metrics.py``."""


def _batch_features(instance: BatchedInstance, batch_index: int) -> tuple[list[int], np.ndarray]:
    keys = instance.batches[batch_index]
    features = np.array([instance.features[key] for key in keys])
    return keys, features


def _cumulative_keys(instance: BatchedInstance, through_batch: int) -> list[int]:
    keys: list[int] = []
    for batch_index in range(through_batch + 1):
        keys.extend(instance.batches[batch_index])
    return keys


def _distortion(instance: BatchedInstance, labels: dict[int, int], centroids: np.ndarray, metric: Metric) -> float:
    keys = list(labels)
    features = metric.prepare(np.array([instance.features[key] for key in keys], dtype=np.float64))
    return float(metric.distance(features, centroids[[labels[key] for key in keys]]).sum())


def fit(instance: BatchedInstance, config: EPOCConfig, *, verbose: bool = False) -> Solution:
    """Run EPOC with one partial_fit per batch B_t.

    All hyperparameters are taken from ``config`` (supplied by the caller).
    When ``verbose`` is true, show a per-batch progress bar on stderr.
    """
    model = EPOC(lambda_=config.lambda_, maximum_centroids=config.maximum_centroids, random_state=config.random_state, metric=config.metric)
    steps: list[SolutionStep] = []
    batch_indices = range(len(instance.batches))
    if verbose:
        batch_indices = tqdm(batch_indices, desc="fit", unit="batch")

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
    distortion = _distortion(instance, final_labels, model.cluster_centers_, get_metric(config.metric))
    return Solution(steps=steps, distortion=distortion)


# ===========================================================================
# C++ wrapper (always uses the compiled extension)
# ===========================================================================


class EPOC:
    """EPOC mini-batch DP-Means (GEMM-EPOC, C++ backend).

    Wraps the native ``_solver_cpp`` engine (``cpp/gemm_epoc_solver.cpp``):
    GEMM speculation, drift certificates, lazy prefix verification, and pruned
    delayed creation. Centers equal the sequential trajectory up to
    floating-point rounding. The random generator stays in Python so the
    first-centroid pick matches NumPy's PCG64 exactly.

    ``metric`` selects the distance behind ``lambda_`` (see ``metrics.py``).
    Every batch must be finite, 2-D and have the dimension of the first batch;
    a rejected batch leaves the model unchanged.
    """

    def __init__(self, *, lambda_: float, maximum_centroids: int, random_state: int = 0, metric: str = "euclidean", _start_index: int | None = None) -> None:
        self._metric = get_metric(metric)
        self._metric.check_lambda(lambda_)
        self._generator = np.random.default_rng(random_state)
        self._start_index = _start_index
        self._first_batch = True
        self._dim: int | None = None
        self._engine = _CppEngine(lambda_, maximum_centroids, self._metric.kernel)

    def _as_batch(self, features: np.ndarray) -> np.ndarray:
        """Validate ``features`` and return them prepared for the engine: contiguous float64, metric-prepared."""
        x = np.ascontiguousarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError(f"features must be 2-D (n_points, n_dims) with n_dims >= 1, got shape {x.shape}")
        if self._dim is not None and x.shape[1] != self._dim:
            raise ValueError(f"features have {x.shape[1]} dimensions, but the model was fitted on {self._dim}")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite (no NaN or infinity)")
        return np.ascontiguousarray(self._metric.prepare(x))

    def partial_fit(self, features: np.ndarray) -> None:
        if len(features) == 0:
            return
        batch = self._as_batch(features)
        if self._first_batch:
            start = self._start_index if self._start_index is not None else int(self._generator.integers(len(batch)))
            self._engine.partial_fit(batch, start)
            self._first_batch = False
            self._dim = batch.shape[1]
        else:
            self._engine.partial_fit(batch)

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._dim is None:
            raise RuntimeError("the model has no centroids yet: call partial_fit first")
        return self._engine.predict(self._as_batch(features))

    @property
    def cluster_centers_(self) -> np.ndarray | None:
        """Centroids, ``None`` before the first batch. Means for ``"euclidean"``; for ``"cosine"``, the unit
        direction of each cluster's summed rows (the zero vector when that sum cancels exactly)."""
        return self._engine.cluster_centers_

    @property
    def repair_history_(self) -> list[int]:
        """Repairs per processed batch."""
        return self._engine.repair_history_

    @property
    def certified_history_(self) -> list[float]:
        """Fraction of points per batch certified by the a priori drift bound
        (Proposition 4.12, Corollary 4.17) and hence exempt from verification.
        For ``"cosine"`` there is no certificate: ``0.0``, or ``1.0`` while K = 1."""
        return self._engine.certified_history_

    @property
    def load_history_(self) -> list[float]:
        """Per-batch load factor L = ln(1 + b / min_k n_k^0). L < 1 is the
        validity condition for the a priori drift bound (Proposition 4.12).
        ``-1.0`` for a metric without that bound (``"cosine"``)."""
        return self._engine.load_history_

    @property
    def drift_history_(self) -> list[float]:
        """Per-batch a priori uniform drift bound Δ (Proposition 4.12).
        ``-1.0`` when the bound is invalid (L ≥ 1 or K = 1) or the metric has none (``"cosine"``)."""
        return self._engine.drift_history_

    @property
    def eta_history_(self) -> list[float]:
        """Per-batch GEMM rounding bound η (Lemma 4.16). Zero on the
        naive-distance path (no BLAS)."""
        return self._engine.eta_history_
