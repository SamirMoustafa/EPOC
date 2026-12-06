"""Theorem (thm:endtoend) -- End-to-end equivalence.

Claim: Running EPOC (alg:epoc) on every batch of any batch sequence, from the
same initialization as Online (alg:online), yields a state trajectory --
labels, centroids, counts, and number of centroids after every batch --
identical to that of Online.

Test: generate random batch sequences (varying dimension, batch sizes, lambda,
Kmax). Run full Online and full EPOC (including delayed creation) side by side;
after every batch assert K, counts, centroids, and within-batch labels match.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


def delayed_creation(X, mus, ns, lam, kmax):
    """Worst-point scan + lambda test on the post-update codebook (alg:online)."""
    d2 = np.array([((mus - x) ** 2).sum(axis=1).min() for x in X])
    jstar = int(np.argmax(d2))  # first-occurrence tie-break
    if d2[jstar] > lam and len(mus) < kmax:
        mus = np.vstack([mus, X[jstar]])
        ns = np.append(ns, 1)
    return mus, ns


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


def epoc_batch(X, mus0, ns0):
    b, K = len(X), len(mus0)
    zhat = np.array([argmin_sq(x, mus0) for x in X])
    while True:
        states = np.zeros((b, K, X.shape[1]))
        mus = mus0.copy().astype(np.float64)
        ns = ns0.copy().astype(np.int64)
        for i in range(b):
            states[i] = mus
            k = zhat[i]
            ns[k] += 1
            mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
        zstar = np.array([argmin_sq(X[i], states[i]) for i in range(b)])
        diff = np.where(zhat != zstar)[0]
        if len(diff) == 0:
            break
        zhat[int(diff[0])] = zstar[int(diff[0])]
    mus_c = mus0.copy().astype(np.float64)
    ns_c = ns0.copy().astype(np.int64)
    for k in range(K):
        members = X[zhat == k]
        m_k = len(members)
        if m_k:
            mus_c[k] = (ns0[k] * mus0[k] + members.sum(axis=0)) / (ns0[k] + m_k)
        ns_c[k] = ns0[k] + m_k
    return zhat, mus_c, ns_c


def main():
    rng = np.random.default_rng(11)
    trials = 500
    for t in range(trials):
        d = int(rng.integers(1, 5))
        kmax = int(rng.integers(2, 10))
        lam = float(rng.uniform(0.2, 4.0))
        T = int(rng.integers(1, 12))
        x0 = rng.normal(size=d)

        # two independent copies of identical initial state
        on_mus = x0.reshape(1, d).copy()
        on_ns = np.array([1], dtype=np.int64)
        sp_mus = x0.reshape(1, d).copy()
        sp_ns = np.array([1], dtype=np.int64)

        for _ in range(T):
            b = int(rng.integers(1, 15))
            Xb = rng.normal(size=(b, d)) * 1.5

            z_on, on_mus, on_ns = online_batch(Xb, on_mus, on_ns)
            on_mus, on_ns = delayed_creation(Xb, on_mus, on_ns, lam, kmax)

            z_sp, sp_mus, sp_ns = epoc_batch(Xb, sp_mus, sp_ns)
            sp_mus, sp_ns = delayed_creation(Xb, sp_mus, sp_ns, lam, kmax)

            assert np.array_equal(z_on, z_sp), f"labels trial {t}"
            assert len(on_mus) == len(sp_mus), f"K trial {t}"
            assert np.array_equal(on_ns, sp_ns), f"counts trial {t}"
            assert np.allclose(on_mus, sp_mus, atol=1e-9), f"centroids trial {t}"
    print(f"OK  thm:endtoend  ({trials} sequences)")


if __name__ == "__main__":
    main()
