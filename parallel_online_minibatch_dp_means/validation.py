"""Validation helpers: exactness of EPOC and GEMM-EPOC against the sequential
Online reference, floating-point gap, and certificate statistics.

``run_validation_pass`` fits ``online``, ``epoc``, and ``gemm_epoc`` on the same
batches and reports per-batch agreement, so a run can be checked without
affecting any timing loop.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans

# ---------------------------------------------------------------------------
# Public result types
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ExactnessResult:
    """Per-batch exactness comparison of one EPOC variant vs the ``online`` reference."""

    variant: str  # "epoc" or "gemm_epoc"
    batches_total: int
    batches_identical: int  # bit-exact center match (epoc) or K-match (relaxed)
    batches_same_k: int  # batches where K matched (prerequisite for center compare)
    max_center_gap: float  # max |Δμ|_∞ over all batches / centroids / dims (0.0 for bit-exact epoc)


@dataclasses.dataclass
class CertificateSummary:
    """Aggregate certificate statistics over all processed batches."""

    total_batches: int
    frac_l_valid: float  # fraction of batches where L < 1
    mean_l: float  # mean L over L-valid batches (NaN if none)
    mean_certified: float  # mean certified fraction over all batches
    mean_repairs: float  # mean repairs per batch
    max_repairs: int  # worst-case repairs in any batch


@dataclasses.dataclass
class FloatingPointSummary:
    """Floating-point gap report for the relaxed variant."""

    max_center_gap: float  # empirical max |Δμ|_∞
    max_eta: float  # per-distance GEMM rounding bound η (Lemma 5.8)
    mean_eta: float  # mean η over batches


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _make_models(dim: int, lambda_per_dim: float, max_centroids: int, seed: int) -> dict[str, MiniBatchPDCDPMeans]:
    """Create ``online``, ``epoc``, and ``gemm_epoc`` models with shared seed/init."""
    return {
        "online": MiniBatchPDCDPMeans(lambda_=lambda_per_dim * dim, maximum_centroids=max_centroids, random_state=seed, _start_index=3, variant="online"),
        "epoc": MiniBatchPDCDPMeans(lambda_=lambda_per_dim * dim, maximum_centroids=max_centroids, random_state=seed, _start_index=3, variant="epoc"),
        "gemm_epoc": MiniBatchPDCDPMeans(lambda_=lambda_per_dim * dim, maximum_centroids=max_centroids, random_state=seed, _start_index=3, variant="gemm_epoc"),
    }


def _sort_centers(centers: np.ndarray) -> np.ndarray:
    """Lexicographic sort so center order is canonical (matches test_equivalence.py)."""
    if len(centers) == 0:
        return centers
    return centers[np.lexsort(centers.T[::-1])]


def fit_paired_variants(batches: list[np.ndarray], *, dim: int, lambda_per_dim: float, max_centroids: int, seed: int) -> tuple[dict[str, MiniBatchPDCDPMeans], ExactnessResult, ExactnessResult, FloatingPointSummary]:
    """Fit ``online``, ``epoc``, and ``gemm_epoc`` interleaved batch-by-batch.

    Returns the three fitted models plus exactness results for ``epoc`` and
    ``gemm_epoc`` (vs ``online``) and the floating-point gap summary.
    """
    models = _make_models(dim, lambda_per_dim, max_centroids, seed)

    # Accumulators
    # -- epoc (exact) --
    epoc_batches_identical = 0
    epoc_batches_same_k = 0
    epoc_max_gap = 0.0

    # -- gemm_epoc --
    relaxed_batches_same_k = 0
    relaxed_max_gap = 0.0

    n_batches = len(batches)

    for batch in batches:
        # Fit all three on this batch
        for model in models.values():
            model.partial_fit(batch.copy())  # copy: defensive in case engine mutates

        online_centers = np.asarray(models["online"].cluster_centers_)
        epoc_centers = np.asarray(models["epoc"].cluster_centers_)
        relaxed_centers = np.asarray(models["gemm_epoc"].cluster_centers_)

        # --- epoc vs online (bit-exact) ---
        if online_centers.shape == epoc_centers.shape:
            epoc_batches_same_k += 1
            if np.array_equal(online_centers, epoc_centers):
                epoc_batches_identical += 1
            else:
                # Compute max gap even though bit-exact should be 0
                gap = np.max(np.abs(online_centers - epoc_centers))
                epoc_max_gap = max(epoc_max_gap, float(gap))
        else:
            # K mismatch on epoc — exactness violation
            min_k = min(online_centers.shape[0], epoc_centers.shape[0])
            d = online_centers.shape[1]
            gap = np.max(np.abs(_sort_centers(online_centers)[:min_k, :d] - _sort_centers(epoc_centers)[:min_k, :d]))
            epoc_max_gap = max(epoc_max_gap, float(gap))

        # --- gemm_epoc vs online (fp-close) ---
        if online_centers.shape == relaxed_centers.shape:
            relaxed_batches_same_k += 1
            gap = np.max(np.abs(online_centers - relaxed_centers))
        else:
            min_k = min(online_centers.shape[0], relaxed_centers.shape[0])
            d = online_centers.shape[1]
            gap = np.max(np.abs(_sort_centers(online_centers)[:min_k, :d] - _sort_centers(relaxed_centers)[:min_k, :d]))
        relaxed_max_gap = max(relaxed_max_gap, float(gap))

    epoc_result = ExactnessResult(variant="epoc", batches_total=n_batches, batches_identical=epoc_batches_identical, batches_same_k=epoc_batches_same_k, max_center_gap=epoc_max_gap)

    relaxed_result = ExactnessResult(variant="gemm_epoc", batches_total=n_batches, batches_identical=relaxed_batches_same_k, batches_same_k=relaxed_batches_same_k, max_center_gap=relaxed_max_gap)

    fp_summary = summarize_relaxed_fp(models["gemm_epoc"], relaxed_max_gap)

    return models, epoc_result, relaxed_result, fp_summary


# ---------------------------------------------------------------------------
# Certificate / floating-point summarizers
# ---------------------------------------------------------------------------


def summarize_certificate(model: MiniBatchPDCDPMeans) -> CertificateSummary:
    """Aggregate per-batch certificate statistics from an EPOC or EPOC-relaxed model."""
    load_hist = model.load_history_
    cert_hist = model.certified_history_
    repair_hist = model.repair_history_

    if load_hist is None or cert_hist is None or repair_hist is None:
        return CertificateSummary(total_batches=0, frac_l_valid=0.0, mean_l=math.nan, mean_certified=0.0, mean_repairs=0.0, max_repairs=0)

    total = len(load_hist)
    if total == 0:
        return CertificateSummary(total_batches=0, frac_l_valid=0.0, mean_l=math.nan, mean_certified=0.0, mean_repairs=0.0, max_repairs=0)

    valid_loads = [load for load in load_hist if load < 1.0]
    frac_l_valid = len(valid_loads) / total
    mean_l = float(np.mean(valid_loads)) if valid_loads else math.nan

    mean_certified = float(np.mean(cert_hist))
    mean_repairs = float(np.mean(repair_hist))
    max_repairs = int(np.max(repair_hist))

    return CertificateSummary(total_batches=total, frac_l_valid=frac_l_valid, mean_l=mean_l, mean_certified=mean_certified, mean_repairs=mean_repairs, max_repairs=max_repairs)


def summarize_relaxed_fp(model_relaxed: MiniBatchPDCDPMeans, max_center_gap: float) -> FloatingPointSummary:
    """Extract fp error statistics from the relaxed model."""
    eta_hist = model_relaxed.eta_history_

    if eta_hist is None or len(eta_hist) == 0:
        return FloatingPointSummary(max_center_gap=max_center_gap, max_eta=0.0, mean_eta=0.0)

    max_eta = float(np.max(eta_hist))
    mean_eta = float(np.mean(eta_hist))

    return FloatingPointSummary(max_center_gap=max_center_gap, max_eta=max_eta, mean_eta=mean_eta)


# ---------------------------------------------------------------------------
# Validation runner (one-shot for scripts/benchmark.py)
# ---------------------------------------------------------------------------


def run_validation_pass(batches: list[np.ndarray], *, dim: int, lambda_per_dim: float, max_centroids: int, seed: int) -> dict[str, Any]:
    """Run paired variants + summarise for one (N, dim) row.

    Returns a dict ready for table formatting in scripts/benchmark.py.
    """
    models, epoc_exact, relaxed_exact, fp_summary = fit_paired_variants(batches, dim=dim, lambda_per_dim=lambda_per_dim, max_centroids=max_centroids, seed=seed)
    cert = summarize_certificate(models["epoc"])

    return {
        "dim": dim,
        # Exactness
        "epoc_identical": f"{epoc_exact.batches_identical}/{epoc_exact.batches_total}",
        "epoc_max_gap": epoc_exact.max_center_gap,
        "relaxed_max_gap": relaxed_exact.max_center_gap,
        # Floating point
        "max_eta": fp_summary.max_eta,
        # Certificate
        "frac_l_valid": cert.frac_l_valid,
        "mean_l": cert.mean_l,
        "mean_certified": cert.mean_certified,
        "mean_repairs": cert.mean_repairs,
        "max_repairs": cert.max_repairs,
    }
