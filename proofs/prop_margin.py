"""Proposition (prop:margin) -- Drift-margin label stability.

Claim: Let Delta_k bound every intermediate displacement of centroid k. Define
the snapshot margin of x_i as

    m_i = min_{k != zhat_i} ( ||x_i - mu_k^0|| - ||x_i - mu_{zhat_i}^0|| ),

where zhat_i is the snapshot-nearest label. If

    m_i > Delta_{zhat_i} + max_{k != zhat_i} Delta_k,

then z_i^seq = zhat_i regardless of x_i's position in the batch.

Test: run Online to obtain the TRUE per-centroid displacement bounds Delta_k
(the tightest valid ones = realized max displacement) and the sequential labels.
For each point, compute the margin and the RHS; whenever the hypothesis holds,
assert the sequential label equals the speculated label.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def run_online(X, mus0, ns0):
    K = len(mus0)
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    zseq = np.empty(len(X), dtype=int)
    max_disp = np.zeros(K)
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        zseq[i] = k
        ns[k] += 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        max_disp[k] = max(max_disp[k], float(np.linalg.norm(mus[k] - mus0[k])))
    return zseq, max_disp


def main():
    rng = np.random.default_rng(19)
    trials = 3000
    certified_total = 0
    for t in range(trials):
        d = int(rng.integers(1, 5))
        K = int(rng.integers(2, 6))  # need >=2 centroids for a margin
        b = int(rng.integers(1, 25))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 15, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        zseq, delta = run_online(X, mus0, ns0)  # delta_k = realized max disp (valid bound)

        d0 = np.sqrt(((mus0[None, :, :] - X[:, None, :]) ** 2).sum(axis=2))  # (b,K)
        for i in range(b):
            zhat = int(np.argmin(d0[i]))
            others = [k for k in range(K) if k != zhat]
            margin = min(d0[i, k] - d0[i, zhat] for k in others)
            rhs = delta[zhat] + max(delta[k] for k in others)
            if margin > rhs:  # hypothesis satisfied
                certified_total += 1
                assert zseq[i] == zhat, f"margin hypothesis held but seq label != speculated trial {t}, i={i}: seq={zseq[i]}, hat={zhat}"
    assert certified_total > 0, "no point ever satisfied the hypothesis; vacuous"
    print(f"OK  prop:margin  ({trials} trials, {certified_total} certified pts)")


if __name__ == "__main__":
    main()
