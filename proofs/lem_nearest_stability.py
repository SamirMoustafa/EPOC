"""Lemma (lem:nearest-stability) -- Nearest-distance stability.

Claim: Let Delta be an a priori valid uniform drift bound. With
    d_i^0 = min_k ||x_i - mu_k^0||   (nearest snapshot distance)
    d_i^f = min_k ||x_i - mu_k^final||   (nearest post-batch distance)
every point satisfies |d_i^f - d_i^0| <= Delta.

Test: run Online to get final centroids and the realized max displacement (a
valid Delta). For every point, compute d_i^0 and d_i^f and assert
|d_i^f - d_i^0| <= Delta. We use the realized max displacement as Delta (the
tightest valid uniform bound), which is the strongest form of the claim; we
also confirm the a priori D0 L/(1-L) works when L<1.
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


def main():
    rng = np.random.default_rng(24)
    trials = 4000
    tol = 1e-9
    for t in range(trials):
        d = int(rng.integers(1, 5))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 25))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 100, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        mu_final, max_disp = run_online(X, mus0, ns0)
        Delta = max_disp  # tightest valid uniform drift bound

        d0 = np.sqrt(((mus0[None] - X[:, None]) ** 2).sum(2)).min(1)
        df = np.sqrt(((mu_final[None] - X[:, None]) ** 2).sum(2)).min(1)

        assert np.all(np.abs(df - d0) <= Delta + tol), f"nearest-distance stability violated trial {t}: max|df-d0|={np.abs(df - d0).max()}, Delta={Delta}"

        # also confirm with a priori Delta when available
        L = float(np.log1p(b / ns0.min()))
        if L < 1.0:
            D0 = float(d0.max())
            Delta_ap = D0 * L / (1.0 - L)
            assert np.all(np.abs(df - d0) <= Delta_ap + tol), f"a priori Delta failed stability trial {t}"
    print(f"OK  lem:nearest-stability  ({trials} trials)")


if __name__ == "__main__":
    main()
