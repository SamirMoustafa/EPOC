"""Shared types and split helper for clustering datasets.

Actual data loading lives in ``datasets.py`` — pass a dataset name to
``datasets.load_dataset(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


def train_val_test_split(
    features: np.ndarray, labels: np.ndarray, validation_fraction: float, test_fraction: float, random_state: int = 1
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Same split protocol as ``paper_code/evaluations.py`` in pdc-dp-means."""
    train_f, test_f, train_l, test_l = train_test_split(features, labels, test_size=test_fraction, random_state=random_state, stratify=labels)
    train_f, val_f, train_l, val_l = train_test_split(train_f, train_l, test_size=validation_fraction, random_state=random_state, stratify=train_l)
    return (train_f, train_l), (val_f, val_l), (test_f, test_l)


@dataclass
class GroupedClusteringInstance:
    """A mini-batch nonparametric clustering instance.

    Each observation is keyed by a unique integer. ``ground_truth`` maps each key
    to the generative cluster id (for NMI evaluation).
    """

    features: dict[int, np.ndarray]
    ground_truth: dict[int, int]
    batch_size: int
    batches: list[list[int]]
    component_centers: np.ndarray
    cluster_std: float

    @property
    def index_set(self) -> list[int]:
        return [key for batch in self.batches for key in batch]


@dataclass
class Dataset:
    """Train/val/test arrays plus a batched training instance for single-pass methods."""

    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    instance: GroupedClusteringInstance
