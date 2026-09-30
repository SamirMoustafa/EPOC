"""GemmEPOC: torch front-end for the GEMM-EPOC algorithm.

PyTorch implementation of one GEMM-EPOC mini-batch step
(``cpp/gemm_epoc_solver.cpp``) plus an optional native CUDA fast path when the
``gemm_epoc_cuda`` extension is built.

Backend rules:

- Pure-PyTorch ATen path (default): any dtype/device. float64 results match the
  C++ ``gemm_epoc`` engine to rtol=atol=1e-10; predict labels match exactly
  (ties: smallest cluster index, strict ``<``, same as the C++ loops).
- Native path: CUDA float32/float64 with the extension loaded and
  ``use_native`` not set to False. float32 uses a documented looser tolerance
  (5e-5, following the reference package). No bit-exactness vs ``online`` is
  claimed; the exact variant ``epoc`` stays on the C++ engine.
- Device/dtype are locked by the first non-empty batch; mismatches raise
  ValueError. CUDA tensors are never copied to CPU to fake a pass.
- First center is ``features[start_index]`` (count 1, NOT the batch mean);
  ``start_index`` is drawn in Python from ``numpy``'s PCG64 so the pick matches
  the NumPy wrapper exactly.

The NumPy ``MiniBatchPDCDPMeans(variant="gemm_epoc")`` wrapper keeps using the
C++ engine forever; this class is an additional engine.
"""

from __future__ import annotations

import bisect

import numpy as np
import torch

from .gemm_epoc_cuda_extension import cuda_extension, cuda_extension_available

__all__ = ["GemmEPOC", "cuda_extension_available", "commit_centers", "squared_distances"]

_NATIVE_DTYPES = (torch.float32, torch.float64)

# Lemma 4.5 eta bound: eta^2 = 8*(d+4)*eps*M^2 with eps the dtype's unit
# roundoff. float64 uses 2^-52 (= std::numeric_limits<double>::epsilon());
# float32 uses 2^-24 as a conservative extension of the fp64-only proof.
_EPS = {torch.float64: 2.0**-52, torch.float32: 2.0**-24}


def squared_distances(data: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """||x - c||^2 for all pairs via the GEMM expansion (docs SS4.6), clamped at 0."""
    xnorm2 = data.pow(2).sum(-1)
    cnorm2 = centers.pow(2).sum(-1)
    gram = data.matmul(centers.transpose(0, 1))
    return (xnorm2.unsqueeze(1) + cnorm2.unsqueeze(0) - 2.0 * gram).clamp_min(0.0)


def commit_centers(centers: torch.Tensor, counts: torch.Tensor, sums: torch.Tensor, member_counts: torch.Tensor) -> None:
    """Corollary 1.1 commit: mu_k = (n_k * mu_k + sum_k) / (n_k + m_k). In place."""
    new_counts = counts + member_counts
    hit = member_counts > 0
    centers[hit] = (counts[hit].unsqueeze(1) * centers[hit] + sums[hit]) / new_counts[hit].unsqueeze(1)
    counts.copy_(new_counts)


class GemmEPOC:
    """GEMM-EPOC mini-batch PDC-DP-Means on torch tensors (PyTorch + optional CUDA paths)."""

    def __init__(self, *, lambda_: float, maximum_centroids: int, random_state: int = 0, _start_index: int | None = None, use_native: bool | None = None) -> None:
        if maximum_centroids <= 0:
            raise ValueError("maximum_centroids must be >= 1")
        if use_native not in (None, True, False):
            raise ValueError("use_native must be None, True, or False")
        self.lambda_ = float(lambda_)
        self.maximum_centroids = int(maximum_centroids)
        # RNG stays in Python so the first-centroid pick matches NumPy's PCG64
        # exactly (mirror of solver.py's MiniBatchPDCDPMeans wrapper).
        self._generator = np.random.default_rng(random_state)
        self._start_index = _start_index
        self.use_native = use_native

        self.centers: torch.Tensor | None = None
        self.counts: torch.Tensor | None = None
        self.n_clusters = 0
        self.preallocated = False
        self.n_clusters_tensor: torch.Tensor | None = None

        self._backend: str | None = None  # "torch" | "native"
        self._dtype: torch.dtype | None = None
        self._device: torch.device | None = None

        self.repair_history_: list[int] = []
        self.certified_history_: list[float] = []
        self.load_history_: list[float] = []
        self.drift_history_: list[float] = []
        self.eta_history_: list[float] = []

    def _should_use_native(self, features: torch.Tensor) -> bool:
        if self.use_native is not None:
            return self.use_native
        return bool(features.is_cuda and features.dtype in _NATIVE_DTYPES and cuda_extension() is not None)

    def _require_extension(self) -> None:
        if cuda_extension() is None:
            raise RuntimeError(
                "use_native=True requires the native CUDA extension, which is not built. "
                "Rebuild with `uv pip install -e .` (or set EPOC_FORCE_CPU=1 to build without it)."
            )

    def _init_state(self, features: torch.Tensor, start: int) -> None:
        d = features.shape[1]
        if self._backend == "native":
            # Preallocate so birth never reallocates on device; active rows are
            # addressed via n_clusters / n_clusters_tensor.
            self.centers = torch.zeros(self.maximum_centroids, d, dtype=features.dtype, device=features.device)
            self.counts = torch.zeros(self.maximum_centroids, dtype=features.dtype, device=features.device)
            self.centers[0] = features[start]
            self.counts[0] = 1.0
            self.n_clusters = 1
            self.n_clusters_tensor = torch.tensor([1], dtype=torch.int64, device=features.device)
            self.preallocated = True
        else:
            self.centers = features[start : start + 1].clone()
            self.counts = torch.ones(1, dtype=features.dtype, device=features.device)
            self.n_clusters = 1
            self.preallocated = False

    def partial_fit(self, features: torch.Tensor) -> None:
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim != 2:
            raise ValueError("features must be 2-D (n_points, n_dims)")
        n = features.shape[0]
        if n == 0:
            return  # empty batch is a no-op, even before the first fit

        if self._backend is None:
            # First non-empty batch locks backend, dtype and device.
            self._backend = "native" if self._should_use_native(features) else "torch"
            if self._backend == "native":
                self._require_extension()
            self._dtype = features.dtype
            self._device = features.device
            start = self._start_index if self._start_index is not None else int(self._generator.integers(n))
            if start < 0 or start >= n:
                start = 0
            self._init_state(features, start)
        else:
            if features.device != self._device:
                raise ValueError(f"features device {features.device} does not match model device {self._device}")
            if features.dtype != self._dtype:
                raise ValueError(f"features dtype {features.dtype} does not match model dtype {self._dtype}")

        if self._backend == "native":
            self._partial_fit_native(features)
        else:
            self._partial_fit_pytorch(features)

    def _partial_fit_pytorch(self, features: torch.Tensor) -> None:
        n, d = features.shape
        k = self.n_clusters
        centers = self.centers
        counts = self.counts
        dtype = features.dtype
        device = features.device

        # Round 0 speculation against the frozen start-of-batch centers.
        xnorm2 = features.pow(2).sum(-1)
        cnorm2 = centers.pow(2).sum(-1)
        dist2 = squared_distances(features, centers)

        best_sq, labels = dist2.min(dim=1)  # strict <, smallest index wins ties
        if k >= 2:
            # second = min over c != best_idx of sq (C++ else-if chain,
            # gemm_distance.h:75-96); ties with best are allowed.
            masked = dist2.clone()
            masked.scatter_(1, labels.unsqueeze(1), torch.full((n, 1), float("inf"), dtype=dtype, device=device))
            second_sq, _ = masked.min(dim=1)
            margins = second_sq.sqrt() - best_sq.sqrt()
        else:
            margins = torch.full((n,), float("inf"), dtype=dtype, device=device)

        d0 = best_sq.sqrt()
        worst_sq = best_sq.max()

        eps = _EPS.get(dtype, torch.finfo(dtype).eps)
        m2 = torch.max(xnorm2.max(), cnorm2.max())
        eta = torch.sqrt(8.0 * (d + 4) * eps * m2)
        snapshot_worst = torch.sqrt(worst_sq) + eta  # D0 includes eta (line 83)

        # A priori drift bound (docs SS4.2); drift < 0 marks "no bound".
        min_count = counts.min()
        load = torch.log1p(n / min_count)
        if load < 1.0:
            drift = snapshot_worst * load / (1.0 - load)
        else:
            drift = torch.tensor(-1.0, dtype=dtype, device=device)

        self.load_history_.append(float(load.item()))
        self.drift_history_.append(float(drift.item()))
        self.eta_history_.append(float(eta.item()))

        # Drift certificate (Corollary 4.2), eta-inflated per Corollary 4.6.
        certify_threshold = float("inf")
        certified = 0
        if k == 1:
            certified = n  # one cluster => one possible label
        elif drift >= 0.0:
            certify_threshold = 2.0 * drift * (1.0 + 1e-9) + 4.0 * eta
            certified = int((margins > certify_threshold).sum().item())

        # Member lists (ascending rows) + per-cluster total sums (Corollary 1.1).
        # CUDA sums accumulate sequentially in ascending-row order so totals
        # (and the centers they produce) are bit-identical to the native sort
        # path and the C++ engine; CPU index_add_ already accumulates in
        # index order. The sequential loop is the documented slow spot of the
        # fallback path at very large n — the native path owns speed.
        members: list[list[int]] = [list() for _ in range(k)]
        sums = torch.zeros(k, d, dtype=dtype, device=device)
        if device.type == "cuda":
            for i, lab in enumerate(labels.tolist()):
                members[lab].append(i)
                sums[lab] = sums[lab] + features[i]
        else:
            sums.index_add_(0, labels, features)
            for i, lab in enumerate(labels.tolist()):
                members[lab].append(i)

        # Verify / repair until fixpoint (Lemma 3.2). Sequential by row: each
        # repair mutates the member lists later rows' prefix centers depend on.
        # Cursor model (mirror of the K3 repair kernel): per-cluster running
        # prefix sums advanced lazily past members with row < i. The pass runs
        # in host numpy floats after ONE batch copy — bit-identical to C++
        # _prefix_center_at/_verify_label_lazy (sequential per-dim accumulation
        # over ascending rows, multiply by the reciprocal, sequential per-dim
        # distance) without a device sync per element.
        repairs = 0
        if k >= 2 and certified < n:
            uncertified = (margins <= certify_threshold).nonzero().flatten().tolist()
            labels_list = labels.tolist()
            features_host = features.cpu().numpy()
            centers_host = centers.cpu().numpy()
            counts_host = counts.cpu().numpy()
            cursors = [0] * k
            psums = [counts_host[c] * centers_host[c] for c in range(k)]
            for i in uncertified:
                for c in range(k):
                    lst = members[c]
                    cur = cursors[c]
                    while cur < len(lst) and lst[cur] < i:
                        psums[c] = psums[c] + features_host[lst[cur]]
                        cur += 1
                    cursors[c] = cur
                fi = features_host[i]
                best = float("inf")
                best_idx = 0
                for c in range(k):
                    cnt = counts_host[c] + cursors[c]  # cursor position == members consumed
                    inv = 1.0 / cnt
                    sq = 0.0
                    psum = psums[c]
                    for dim in range(d):
                        diff = psum[dim] * inv - fi[dim]
                        sq += diff * diff
                    if sq < best:
                        best = sq
                        best_idx = c
                if best_idx != labels_list[i]:
                    previous = labels_list[i]
                    labels_list[i] = best_idx
                    labels[i] = best_idx
                    members[previous].pop(cursors[previous])  # row i sits at the cursor
                    members[best_idx].insert(cursors[best_idx], i)
                    sums[previous] -= features[i]
                    sums[best_idx] += features[i]
                    repairs += 1

        # Commit (Corollary 1.1, O(Kd)).
        member_counts = torch.tensor([len(members[c]) for c in range(k)], dtype=dtype, device=device)
        commit_centers(centers, counts, sums, member_counts)

        # Delayed creation, drift-pruned (SS4.5), eta-widened (SS4.6).
        self._maybe_create_cluster(features, d0, snapshot_worst, drift, eta)

        self.repair_history_.append(repairs)
        self.certified_history_.append(certified / n)

    def _maybe_create_cluster(self, features: torch.Tensor, d0: torch.Tensor, snapshot_worst: torch.Tensor, drift: torch.Tensor, eta: torch.Tensor) -> None:
        k = self.n_clusters
        if k >= self.maximum_centroids:
            return  # creation impossible regardless of the worst distance
        d = self.centers.shape[1]
        dtype = features.dtype
        device = features.device

        worst_row = -1
        worst_sq = -1.0
        if drift >= 0.0:
            delta = drift * (1.0 + 1e-9)
            upper = snapshot_worst + delta
            if upper * upper <= self.lambda_:
                return  # no point can exceed lambda against post-update centers
            cutoff = snapshot_worst - 2.0 * delta - 3.0 * eta
            cand_mask = d0 >= cutoff
        else:
            cand_mask = torch.ones(features.shape[0], dtype=torch.bool, device=device)

        cand_idx = cand_mask.nonzero().flatten()
        if cand_idx.numel():
            # Exact distances against post-update centers (naive per-pair
            # difference expansion, mirroring C++ _nearest_one). CUDA uses a
            # sequential per-candidate accumulation so the born row matches
            # the C++ engine and the native candidate_scan bit-for-bit.
            if device.type == "cuda":
                # One D2H of the candidate rows + centers, then the sequential
                # per-candidate scan runs in host numpy floats — bit-identical
                # to C++ _nearest_one without a .item() sync per element.
                cand_rows = cand_idx.tolist()
                centers_cpu = self.centers.cpu().numpy()
                cand_cpu = features[cand_rows].cpu().numpy()
                best_sqs = []
                for row_arr in cand_cpu:
                    best = float("inf")
                    for c in range(k):
                        sq = 0.0
                        center = centers_cpu[c]
                        for dim in range(d):
                            diff = float(center[dim]) - float(row_arr[dim])
                            sq += diff * diff
                        if sq < best:
                            best = sq
                    best_sqs.append(best)
                worst_pos = 0
                worst_sq = -1.0
                for t, sq in enumerate(best_sqs):  # strict >, ascending: first max wins
                    if sq > worst_sq:
                        worst_sq = sq
                        worst_pos = t
                worst_row = cand_rows[worst_pos]
            else:
                diff = features[cand_idx].unsqueeze(1) - self.centers.unsqueeze(0)
                exact_sq = diff.pow(2).sum(-1)
                nearest, _ = exact_sq.min(dim=1)
                worst_sq, pos = nearest.max(dim=0)  # strict >, ascending: first max wins
                worst_row = int(cand_idx[pos])

        if worst_row >= 0 and worst_sq > self.lambda_:  # strict greater-than
            self.centers = torch.cat([self.centers, features[worst_row : worst_row + 1]])
            self.counts = torch.cat([self.counts, torch.ones(1, dtype=dtype, device=device)])
            self.n_clusters += 1

    def _partial_fit_native(self, features: torch.Tensor) -> None:
        ext = cuda_extension()
        load, drift, eta, certified, repairs, n_clusters_after = ext.partial_fit_batch(
            features.contiguous(),
            self.centers,
            self.counts,
            self.n_clusters_tensor,
            self.n_clusters,
            self.lambda_,
            self.maximum_centroids,
        )
        self.load_history_.append(load)
        self.drift_history_.append(drift)
        self.eta_history_.append(eta)
        self.repair_history_.append(repairs)
        self.certified_history_.append(certified / features.shape[0])
        # Host n_clusters refreshed from the device-side scalar (a birth may
        # have incremented it inside the extension).
        self.n_clusters = n_clusters_after

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")
        if self.n_clusters == 0:
            raise RuntimeError("GemmEPOC is not fitted yet")
        if features.ndim != 2:
            raise ValueError("features must be 2-D (n_points, n_dims)")
        if features.device != self._device:
            raise ValueError(f"features device {features.device} does not match model device {self._device}")
        if features.dtype != self._dtype:
            raise ValueError(f"features dtype {features.dtype} does not match model dtype {self._dtype}")
        if self._backend == "native":
            return cuda_extension().predict(features.contiguous(), self.centers, self.n_clusters)
        active = self.centers[: self.n_clusters]
        return squared_distances(features, active).min(dim=1).indices

    @property
    def cluster_centers_(self) -> torch.Tensor | None:
        if self.centers is None:
            return None
        return self.centers[: self.n_clusters].clone()
