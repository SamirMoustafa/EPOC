"""Plain-NumPy sequential reference for the EPOC tests.

EPOC promises the trajectory of the sequential online algorithm (Section 4.1 of
the paper). Within a batch, points are assigned one by one to the nearest
centroid, and that centroid moves to the running mean of its points. After the
batch, at most one new centroid opens at the point farthest from the updated
codebook, if its squared distance exceeds ``lambda_`` (delayed creation).

This file is a test oracle. It is not part of the package.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def sequential_centers(batches: Iterable[np.ndarray], *, lambda_: float, maximum_centroids: int, start_index: int = 0) -> np.ndarray:
    """Centroids after feeding ``batches`` through the sequential algorithm.

    The first centroid is ``batches[0][start_index]``. Ties in the nearest
    centroid go to the smallest index.
    """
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
