"""Plain-NumPy sequential reference for the EPOC tests.

EPOC promises the trajectory of the sequential online algorithm (Section 4.1 of
the paper). Within a batch, points are assigned one by one to the nearest
centroid, and that centroid moves to the running mean of its points. After the
batch, at most one new centroid opens at the point farthest from the updated
codebook, if its squared distance exceeds ``lambda_`` (delayed creation).

This file is a test oracle. It is not part of the package. A new metric adds a
case here, written in plain NumPy and independent of the engine.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Rows divided by their norm. A zero row stays zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def _sequential_cosine(batches: Iterable[np.ndarray], *, lambda_: float, maximum_centroids: int, start_index: int) -> np.ndarray:
    """Sequential algorithm under cosine distance 1 - cos.

    Rows are normalised first. A cluster keeps the sum of its rows and its centroid
    is the unit direction of that sum (the zero vector when the sum cancels). A point
    goes to the centroid with the largest dot product, ties to the smallest index.
    """
    sums: np.ndarray | None = None
    for batch in batches:
        if len(batch) == 0:
            continue
        rows = _unit(batch)
        if sums is None:
            sums = rows[start_index : start_index + 1].copy()
        centers = _unit(sums)
        for row in rows:
            label = int(np.argmax(centers @ row))
            sums[label] += row
            centers[label] = _unit(sums[label : label + 1])[0]
        distance = 1.0 - np.max(rows @ centers.T, axis=1)
        worst = int(np.argmax(distance))
        if distance[worst] > lambda_ and len(sums) < maximum_centroids:
            sums = np.vstack([sums, rows[worst]])
    assert sums is not None, "no points were fed"
    return _unit(sums)


def sequential_centers(batches: Iterable[np.ndarray], *, lambda_: float, maximum_centroids: int, start_index: int = 0, metric: str = "euclidean") -> np.ndarray:
    """Centroids after feeding ``batches`` through the sequential algorithm.

    The first centroid is ``batches[0][start_index]``. Ties in the nearest
    centroid go to the smallest index. ``metric="cosine"`` returns unit directions.
    """
    if metric == "cosine":
        return _sequential_cosine(batches, lambda_=lambda_, maximum_centroids=maximum_centroids, start_index=start_index)
    assert metric == "euclidean", f"no reference for metric {metric!r}"
    centers: np.ndarray | None = None
    counts: list[float] = []
    for batch in batches:
        if len(batch) == 0:
            continue
        if centers is None:
            centers = batch[start_index : start_index + 1].copy()
            counts = [1.0]
        for point in batch:
            label = int(np.argmin(np.sum((centers - point) ** 2, axis=1)))
            counts[label] += 1.0
            rate = 1.0 / counts[label]
            centers[label] = (1.0 - rate) * centers[label] + rate * point
        nearest_sq = np.min(np.sum((batch[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2), axis=1)
        worst = int(np.argmax(nearest_sq))
        if nearest_sq[worst] > lambda_ and len(centers) < maximum_centroids:
            centers = np.vstack([centers, batch[worst]])
            counts.append(1.0)
    assert centers is not None, "no points were fed"
    return centers
