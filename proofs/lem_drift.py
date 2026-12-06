"""Lemma (lem:drift) -- Harmonic drift bound.

Claim: With D = max_i ||x_i - mu_{z_i^seq}^seq,(i-1)|| the batch-global realized
assignment distance, if centroid k enters with count n0_k and receives m_k
assignments, then EVERY intermediate position of centroid k during the
sequential run satisfies

    ||mu_k^seq,(i) - mu_k^0|| <= Delta_k := sum_{j=1..m_k} D/(n0_k+j)
                                          <= D ln(1 + m_k/n0_k).

Test: run Online on random batches, record D, m_k, and every intermediate
centroid position; assert every displacement from mu_k^0 is within Delta_k, and
that the summation bound is itself within the logarithmic bound.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def run_online_with_trace(X, mus0, ns0):
    """Return per-centroid displacement traces, D, and m_k."""
    K = len(mus0)
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    max_disp = np.zeros(K)  # max ||mu_k^(i) - mu_k^0|| over the batch
    m = np.zeros(K, dtype=np.int64)  # assignments received
    D = 0.0
    # displacement at position 0 is 0 for all k (already covered by init)
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        # realized distance to assigned centroid at its pre-update state
        D = max(D, float(np.linalg.norm(X[i] - mus[k])))
        ns[k] += 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        m[k] += 1
        disp = float(np.linalg.norm(mus[k] - mus0[k]))
        max_disp[k] = max(max_disp[k], disp)
    return max_disp, D, m, ns0


def main():
    rng = np.random.default_rng(18)
    trials = 3000
    tol = 1e-9
    for t in range(trials):
        d = int(rng.integers(1, 6))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 25))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 20, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        max_disp, D, m, n0 = run_online_with_trace(X, mus0, ns0)

        for k in range(K):
            if m[k] == 0:
                assert max_disp[k] == 0.0
                continue
            delta_sum = sum(D / (n0[k] + j) for j in range(1, m[k] + 1))
            delta_log = D * np.log1p(m[k] / n0[k])
            # (a) every intermediate displacement within the summation bound
            assert max_disp[k] <= delta_sum + tol, f"disp exceeds Delta_k (sum) trial {t}, k={k}: {max_disp[k]} > {delta_sum}"
            # (b) summation bound within the logarithmic bound
            assert delta_sum <= delta_log + tol, f"sum bound exceeds log bound trial {t}, k={k}"
    print(f"OK  lem:drift  ({trials} trials)")


if __name__ == "__main__":
    main()
