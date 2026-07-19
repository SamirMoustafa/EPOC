"""Corollary (cor:gemm-creation) -- Drift bound and creation pruning under
GEMM rounding.

Claim: If every snapshot distance is computed with absolute error <= eta, write
d~_i^0 for the computed nearest snapshot distances and D~0 = max_i d~_i^0.
Assume L < 1 and set Delta' = (D~0 + eta) L / (1 - L). Then:
  (1) Validity: Delta' is an a priori valid uniform drift bound.
  (2) Skip: if K = Kmax or (D~0 + eta + Delta')^2 <= lambda, no centroid is
      created and the scan can be skipped.
  (3) Candidate set: every maximizer of d^f lies in
      C' = { i : d~_i^0 >= D~0 - 2 Delta' - 2 eta }; recomputing exact per-pair
      distances over C' returns the same worst point, distance, and decision as
      the full exact scan.

Test: compute d~_i^0 via GEMM (float32); run Online for final centroids and the
realized max displacement (to check validity of Delta'); then compare the
GEMM-pruned creation decision/candidate scan against the full exact scan.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def run_online(X, mus0, ns0):
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    max_disp = 0.0
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        ns[k] += 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        max_disp = max(max_disp, float(np.linalg.norm(mus[k] - mus0[k])))
    return mus, max_disp


def gemm_nearest_f32(X, M):
    Xf = X.astype(np.float32)
    Mf = M.astype(np.float32)
    xn = (Xf * Xf).sum(1, dtype=np.float32)
    mn = (Mf * Mf).sum(1, dtype=np.float32)
    s = xn[:, None] - np.float32(2.0) * (Xf @ Mf.T) + mn[None, :]
    return np.sqrt(np.maximum(s, np.float32(0.0)).min(1)).astype(np.float64)


def main():
    rng = np.random.default_rng(29)
    eps = np.finfo(np.float32).eps
    trials = 5000
    tol = 1e-6
    checked = 0
    for t in range(trials):
        d = int(rng.integers(2, 32))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 25))
        kmax = int(rng.integers(K, K + 5))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 200, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        L = float(np.log1p(b / ns0.min()))
        if L >= 1.0:
            continue

        M2 = max(float((X**2).sum(1).max()), float((mus0**2).sum(1).max()))
        eta = float(np.sqrt(8.0 * (d + 4) * eps * M2))

        dt0 = gemm_nearest_f32(X, mus0)  # computed nearest snapshot distances
        Dt0 = float(dt0.max())
        Delta_p = (Dt0 + eta) * L / (1.0 - L)

        mu_final, max_disp = run_online(X, mus0, ns0)

        # (1) validity: realized displacement within Delta'
        assert max_disp <= Delta_p + tol * (1 + Delta_p), f"Delta' not valid trial {t}: disp={max_disp}, Delta'={Delta_p}"

        # full exact creation scan
        d2f = ((mu_final[None] - X[:, None]) ** 2).sum(2).min(1)
        j_full = int(np.argmax(d2f))
        lam = float(rng.choice([d2f.max() * 2.0, d2f.max() * 0.5]))
        create_full = (d2f[j_full] > lam) and (kmax > K)

        # (2) skip test
        skip = (kmax <= K) or ((Dt0 + eta + Delta_p) ** 2 <= lam)
        if skip:
            assert not create_full, f"skipped but full scan would create trial {t}"

        # (3) candidate set
        Cp = np.where(dt0 >= Dt0 - 2.0 * Delta_p - 2.0 * eta)[0]
        assert j_full in Cp, f"maximizer missing from C' trial {t}"
        d2C = ((mu_final[None] - X[Cp][:, None]) ** 2).sum(2).min(1)
        worst_C = float(d2C.max())
        assert np.isclose(worst_C, d2f[j_full], atol=1e-9), f"candidate-restricted worst distance wrong trial {t}"
        create_pruned = (worst_C > lam) and (kmax > K)
        assert create_pruned == create_full, f"creation decision trial {t}"
        checked += 1
    assert checked > 0, "no L<1 cases; vacuous"
    print(f"OK  cor:gemm-creation  ({checked} cases)")


if __name__ == "__main__":
    main()
