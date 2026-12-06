"""Metrics EPOC can cluster under.

A ``Metric`` fixes what ``lambda_`` thresholds, how rows are prepared before the engine sees
them, and which native kernel runs. To add a metric:

* If the distance becomes squared Euclidean after a row-wise map (for example the Hellinger
  distance after ``sqrt``), reuse the Euclidean kernel: write ``prepare`` and set
  ``kernel="euclidean"``. No C++ is needed, and the Euclidean guarantees hold for the mapped rows.
* Otherwise add a kernel to ``cpp/gemm_epoc_solver.cpp`` (see "Metrics" in its header) and set
  ``kernel`` to its name.

Then list the metric in ``METRICS``, add a case to ``tests/sequential_reference.py`` and an entry
to ``METRIC_LAMBDAS`` in ``tests/test_equivalence.py``, and say in the README what is guaranteed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Metric:
    name: str
    """Public name, the value of ``EPOC(metric=...)``."""

    kernel: str
    """Native kernel that runs the batches: a name known to ``parse_metric`` in the C++ engine."""

    units: str
    """What ``lambda_`` thresholds, for error messages and the README."""

    prepare: Callable[[np.ndarray], np.ndarray]
    """Row-wise map applied to every batch and to ``predict`` input. It receives a finite 2-D float64
    array and raises ``ValueError`` for rows the metric cannot handle."""

    distance: Callable[[np.ndarray, np.ndarray], np.ndarray]
    """Distance in the units of ``lambda_`` between prepared rows ``a[i]`` and ``b[i]``."""

    lambda_range: tuple[float, float] | None = None
    """Accepted ``lambda_`` as ``[low, high)``. ``None`` accepts any value."""

    def check_lambda(self, lambda_: float) -> None:
        if self.lambda_range is None:
            return
        low, high = self.lambda_range
        if not low <= lambda_ < high:
            raise ValueError(f"lambda_ for metric {self.name!r} thresholds the {self.units} and must be in [{low}, {high}), got {lambda_}")


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalise rows. Dividing by the largest entry first keeps the norm from overflowing or underflowing."""
    scale = np.max(np.abs(x), axis=1, keepdims=True)
    if not scale.all():
        raise ValueError("metric 'cosine' needs non-zero rows: a zero row has no direction")
    y = x / scale
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def _squared_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a - b) ** 2, axis=1)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(a * b, axis=1)


EUCLIDEAN = Metric(name="euclidean", kernel="euclidean", units="squared Euclidean distance", prepare=_identity, distance=_squared_euclidean)

COSINE = Metric(name="cosine", kernel="cosine", units="cosine distance 1 - cos(angle)", prepare=_unit_rows, distance=_cosine_distance, lambda_range=(1e-9, 2.0))

METRICS: dict[str, Metric] = {metric.name: metric for metric in (EUCLIDEAN, COSINE)}


def get_metric(name: str) -> Metric:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; available: {', '.join(sorted(METRICS))}")
    return METRICS[name]
