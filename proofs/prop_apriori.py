"""Proposition (prop:apriori) -- A priori drift bound.

Claim: With
    D0 := max_i min_k ||x_i - mu_k^0||,
    L  := ln(1 + b / min_k n0_k),
both computable from the snapshot + speculation pass alone, if L < 1 then every
intermediate position of every centroid during the sequential run satisfies

    ||mu_k^seq,(i) - mu_k^0|| <= Delta := D0 L / (1 - L).

Test: run Online on random batches; compute D0, L, Delta from the snapshot only.
On the cases with L < 1, assert that the realized maximum displacement of every
centroid is within Delta. (For L >= 1 the certificate is vacuous, skipped.)
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def run_online_maxdisp(X, mus0, ns0):
    K = len(mus0)
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    max_disp = np.zeros(K)
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        ns[k] += 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        max_disp[k] = max(max_disp[k], float(np.linalg.norm(mus[k] - mus0[k])))
    return max_disp


def main():
    rng = np.random.default_rng(21)
    trials = 6000
    tol = 1e-9
    checked = 0
    for t in range(trials):
        d = int(rng.integers(1, 5))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 30))
        mus0 = rng.normal(size=(K, d))
        # bias toward mature counts so that L < 1 happens often
        ns0 = rng.integers(1, 200, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        D0 = float(np.max(np.sqrt(((mus0[None] - X[:, None]) ** 2).sum(2)).min(1)))
        L = float(np.log1p(b / ns0.min()))
        if L >= 1.0:
            continue  # certificate vacuous
        Delta = D0 * L / (1.0 - L)

        max_disp = run_online_maxdisp(X, mus0, ns0)
        assert np.all(max_disp <= Delta + tol), f"displacement exceeds a priori Delta trial {t}: max={max_disp.max()}, Delta={Delta}, L={L}"
        checked += 1
    assert checked > 0, "no L<1 cases generated; vacuous"
    print(f"OK  prop:apriori  ({checked} cases with L<1)")


if __name__ == "__main__":
    main()
