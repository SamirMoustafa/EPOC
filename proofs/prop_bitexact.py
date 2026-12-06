"""Proposition (prop:bitexact) -- Bit-exact reproduction under a fixed configuration.

Claim: With deterministic floating point under a fixed configuration, if EPOC
is modified so that (i) reconstruction replays eq:recursion within each
centroid in within-batch order, (ii) commit likewise replays eq:recursion
rather than the closed form, and (iii) speculation/verification evaluate
distances with the same per-pair arithmetic, order, and tie-breaking as Online
(conv:ties), then EPOC's labels, centroids, and counts are BIT-identical to
Online's after every batch.

Test: run Online and replay-EPOC with identical scalar operations. Compare
centroids by exact bit pattern (numpy .tobytes()), not tolerance. Contrast with
the closed-form commit, which is only equal up to rounding -- we show it can
differ bit-wise, motivating why replay is required for bit-exactness.

Note: the per-centroid replay must use EXACTLY the operation sequence Online
applies to that centroid (delete other-label updates from the stream). That is
what makes the bytes match.
"""

import numpy as np


def dist2_perpair(x, mus):
    """Squared distances computed per pair in a fixed order (matches Online)."""
    return np.array([np.dot(x - mu, x - mu) for mu in mus], dtype=np.float64)


def argmin_sq(x, mus):
    return int(np.argmin(dist2_perpair(x, mus)))


def online_batch(X, mus0, ns0):
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    z = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        k = argmin_sq(X[i], mus)
        z[i] = k
        ns[k] = ns[k] + 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
    return z, mus, ns


def replay_prefix_states(X, zhat, mus0, ns0):
    """Reconstruct by replaying eq:recursion per centroid, in batch order (mod (i))."""
    b, K = len(X), len(mus0)
    states = np.zeros((b, K, X.shape[1]), dtype=np.float64)
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    for i in range(b):
        states[i] = mus
        k = zhat[i]
        ns[k] = ns[k] + 1
        # identical scalar op to Online for centroid k
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
    return states


def epoc_bitexact(X, mus0, ns0):
    b = len(X)
    zhat = np.array([argmin_sq(x, mus0) for x in X])
    while True:
        states = replay_prefix_states(X, zhat, mus0, ns0)
        zstar = np.array([int(np.argmin(dist2_perpair(X[i], states[i]))) for i in range(b)])
        diff = np.where(zhat != zstar)[0]
        if len(diff) == 0:
            break
        zhat[int(diff[0])] = zstar[int(diff[0])]
    # commit-by-replay (ii): replay per centroid in batch order == Online's stream
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    for i in range(b):
        k = zhat[i]
        ns[k] = ns[k] + 1
        mus[k] = (1.0 - 1.0 / ns[k]) * mus[k] + (1.0 / ns[k]) * X[i]
    return zhat, mus, ns


def closed_form_commit(X, zhat, mus0, ns0):
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    for k in range(len(mus0)):
        members = X[zhat == k]
        m = len(members)
        if m:
            mus[k] = (ns0[k] * mus0[k] + members.sum(axis=0)) / (ns0[k] + m)
        ns[k] = ns0[k] + m
    return mus, ns


def main():
    rng = np.random.default_rng(14)
    trials = 3000
    closed_form_differences = 0
    for t in range(trials):
        d = int(rng.integers(1, 6))
        K = int(rng.integers(1, 6))
        b = int(rng.integers(1, 20))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 6, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        z_on, mu_on, n_on = online_batch(X, mus0, ns0)
        z_sp, mu_sp, n_sp = epoc_bitexact(X, mus0, ns0)

        # BIT-exact comparison
        assert np.array_equal(z_on, z_sp), f"labels trial {t}"
        assert np.array_equal(n_on, n_sp), f"counts trial {t}"
        assert mu_on.tobytes() == mu_sp.tobytes(), f"centroids not bit-identical trial {t}"

        # closed form matches to tolerance but may differ bit-wise (Remark 2.13)
        mu_cf, _ = closed_form_commit(X, z_on, mus0, ns0)
        assert np.allclose(mu_cf, mu_on, atol=1e-9)
        if mu_cf.tobytes() != mu_on.tobytes():
            closed_form_differences += 1
    print(f"OK  prop:bitexact  ({trials} trials; replay bit-identical, closed-form differed bit-wise in {closed_form_differences})")


if __name__ == "__main__":
    main()
