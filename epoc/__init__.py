"""EPOC: Exact Parallel Online Clustering (parallel online mini-batch DP-Means)."""

from .solver import EPOC, BatchedInstance, EPOCConfig, Solution, SolutionStep, fit

__all__ = ["EPOC", "BatchedInstance", "EPOCConfig", "Solution", "SolutionStep", "fit"]
