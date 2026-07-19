"""Lemma (lem:prefix-exact) -- Prefix exactness.

Claim: In ANY repair round of EPOC (alg:epoc), with current labels z_hat,
reconstructed states mu_k^(i), verification labels z*_i, and earliest mismatch
i* (= b+1 if none), for every i < i* and every k:

    z_hat_i = z_i^seq        and        mu_k^(i) = mu_k^seq,(i).

Test: run the EPOC repair loop; at the start of *every* round, compute the
Online (sequential) labels and prefix states independently, find i*, and assert
that for all positions before i* the current guessed labels and reconstructed
prefix states already coincide with the sequential ones.
"""

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


# ---- Online (sequential MacQueen) reference: labels + all prefix states ----
def online_batch(X, mus0, ns0):
    b, K = len(X), len(mus0)
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    zseq = np.empty(b, dtype=int)
    prefix_states = np.zeros((b + 1, K, X.shape[1]))  # state[i] = before point i
    for i in range(b):
        prefix_states[i] = mus
        z = argmin_sq(X[i], mus)
        zseq[i] = z
        ns[z] += 1
        mus[z] = (1.0 - 1.0 / ns[z]) * mus[z] + (1.0 / ns[z]) * X[i]
    prefix_states[b] = mus
    return zseq, prefix_states


# ---- EPOC building blocks ----
def reconstruct(X, zhat, mus0, ns0):
    b, K = len(X), len(mus0)
    states = np.zeros((b, K, X.shape[1]))
    mus = mus0.copy().astype(np.float64)
    ns = ns0.copy().astype(np.int64)
    for i in range(b):
        states[i] = mus
        z = zhat[i]
        ns[z] += 1
        mus[z] = (1.0 - 1.0 / ns[z]) * mus[z] + (1.0 / ns[z]) * X[i]
    return states


def main():
    rng = np.random.default_rng(8)
    trials = 800
    checked_rounds = 0
    for t in range(trials):
        d = int(rng.integers(1, 4))
        K = int(rng.integers(1, 5))
        b = int(rng.integers(1, 16))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 5, size=K).astype(np.int64)
        X = rng.normal(size=(b, d)) * 1.5

        zseq, seq_states = online_batch(X, mus0, ns0)

        # EPOC loop, checking the lemma at the start of each round
        zhat = np.array([argmin_sq(x, mus0) for x in X])
        for _ in range(b + 2):
            states = reconstruct(X, zhat, mus0, ns0)
            zstar = np.array([argmin_sq(X[i], states[i]) for i in range(b)])
            diff = np.where(zhat != zstar)[0]
            istar = int(diff[0]) if len(diff) else b

            # ---- the lemma: positions before i* match Online ----
            for i in range(istar):
                assert zhat[i] == zseq[i], f"label mismatch pre-i* trial {t}, i={i}"
                assert np.allclose(states[i], seq_states[i], atol=1e-9), f"prefix-state mismatch pre-i* trial {t}, i={i}"
            checked_rounds += 1

            if istar == b:
                break
            zhat[istar] = zstar[istar]
    print(f"OK  lem:prefix-exact  ({trials} trials, {checked_rounds} rounds)")


if __name__ == "__main__":
    main()
