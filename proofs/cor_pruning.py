"""Corollary (cor:pruning) -- Certified-point pruning.

Claim: Let Delta be an a priori valid uniform drift bound. Call point i certified
if its snapshot margin m_i > 2 Delta, and let U be the uncertified points. Then
EPOC (alg:epoc) stays exact when verify/repair scan only U:
  (1) a certified point's label is never modified and already equals its
      sequential label;
  (2) the pruned loop terminates in <= |U| repairs, and on termination
      zhat_i = z_i^seq for ALL i; committed centroids/counts equal Online's.

Test: use the a priori Delta = D0 L/(1-L) (when L<1). Run the PRUNED EPOC loop
(only uncertified points are verified/repaired) and compare its final labels,
centroids, and counts against the full Online reference. Also check (1)
directly: certified labels never change and equal the sequential labels.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def online_batch(X, mus0, ns0):
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    z = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        z[i] = k
        ns[k] += 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
    return z, mus, ns


def pruned_epoc(X, mus0, ns0, Delta):
    b, K = len(X), len(mus0)
    d0 = np.sqrt(((mus0[None] - X[:, None]) ** 2).sum(2))  # (b, K)
    zhat = d0.argmin(1)
    # margins
    if K == 1:
        certified = np.ones(b, dtype=bool)  # degenerate case, Remark 2.23
    else:
        sorted_d = np.sort(d0, axis=1)
        margin = sorted_d[:, 1] - sorted_d[:, 0]
        certified = margin > 2.0 * Delta
    U = np.where(~certified)[0]

    repairs = 0
    while True:
        states = np.zeros((b, K, X.shape[1]))
        mus = mus0.copy().astype(np.float64)
        ns = ns0.copy().astype(np.int64)
        for i in range(b):
            states[i] = mus
            k = zhat[i]
            ns[k] += 1
            mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        # verify only uncertified points
        mismatch = -1
        for i in U:
            zi = argmin_sq(X[i], states[i])
            if zi != zhat[i]:
                mismatch = i
                zstar_i = zi
                break
        if mismatch == -1:
            break
        zhat[mismatch] = zstar_i
        repairs += 1
        assert repairs <= len(U), "exceeded |U| repairs"
    # commit
    mus_c = mus0.copy().astype(np.float64)
    ns_c = ns0.copy().astype(np.int64)
    for k in range(K):
        members = X[zhat == k]
        m = len(members)
        if m:
            mus_c[k] = (ns0[k] * mus0[k] + members.sum(axis=0)) / (ns0[k] + m)
        ns_c[k] = ns0[k] + m
    return zhat, mus_c, ns_c, certified


def main():
    rng = np.random.default_rng(22)
    trials = 4000
    checked = 0
    for t in range(trials):
        d = int(rng.integers(1, 5))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 25))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 200, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        D0 = float(np.max(np.sqrt(((mus0[None] - X[:, None]) ** 2).sum(2)).min(1)))
        L = float(np.log1p(b / ns0.min()))
        if K > 1 and L >= 1.0:
            continue  # a priori Delta unavailable; full scan (not this corollary)
        Delta = 0.0 if K == 1 else D0 * L / (1.0 - L)

        z_on, mu_on, n_on = online_batch(X, mus0, ns0)
        z_sp, mu_sp, n_sp, certified = pruned_epoc(X, mus0, ns0, Delta)

        # (2) full exactness despite pruning
        assert np.array_equal(z_on, z_sp), f"labels trial {t}"
        assert np.array_equal(n_on, n_sp), f"counts trial {t}"
        assert np.allclose(mu_on, mu_sp, atol=1e-9), f"centroids trial {t}"
        # (1) certified labels already equal sequential labels
        d0 = np.sqrt(((mus0[None] - X[:, None]) ** 2).sum(2))
        zhat0 = d0.argmin(1)
        assert np.array_equal(z_on[certified], zhat0[certified]), f"certified label != sequential label trial {t}"
        checked += 1
    assert checked > 0, "no applicable cases; vacuous"
    print(f"OK  cor:pruning  ({checked} cases)")


if __name__ == "__main__":
    main()
