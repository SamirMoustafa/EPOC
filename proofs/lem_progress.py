"""Lemma (lem:progress) -- Strict progress.

Claim: If round r has earliest mismatch i*_r and the repair sets
z_hat_{i*_r} <- z*_{i*_r}, then round r+1's earliest mismatch satisfies
i*_{r+1} > i*_r. In particular no repaired position is ever repaired again.

Test: run the EPOC repair loop and record the earliest-mismatch index each round.
Assert the sequence is strictly increasing until termination (i*=b+1), and that
the multiset of repaired positions has no repeats.
"""

import itertools

import numpy as np


def argmin_sq(x, mus):
    return int(np.argmin(((mus - x) ** 2).sum(axis=1)))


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
    rng = np.random.default_rng(9)
    trials = 1500
    for t in range(trials):
        d = int(rng.integers(1, 4))
        K = int(rng.integers(1, 5))
        b = int(rng.integers(1, 18))
        mus0 = rng.normal(size=(K, d))
        ns0 = rng.integers(1, 5, size=K).astype(np.int64)  # small -> more repairs
        X = rng.normal(size=(b, d)) * 1.5

        zhat = np.array([argmin_sq(x, mus0) for x in X])
        istar_seq = []
        repaired_positions = []
        for _ in range(b + 2):
            states = reconstruct(X, zhat, mus0, ns0)
            zstar = np.array([argmin_sq(X[i], states[i]) for i in range(b)])
            diff = np.where(zhat != zstar)[0]
            istar = int(diff[0]) if len(diff) else b
            istar_seq.append(istar)
            if istar == b:
                break
            repaired_positions.append(istar)
            zhat[istar] = zstar[istar]

        # strictly increasing earliest-mismatch across rounds
        for a, bb in itertools.pairwise(istar_seq):
            assert bb > a, f"i* not strictly increasing trial {t}: {istar_seq}"
        # no position repaired twice
        assert len(repaired_positions) == len(set(repaired_positions)), f"a position was repaired twice trial {t}: {repaired_positions}"
        # at most b repairs
        assert len(repaired_positions) <= b
    print(f"OK  lem:progress  ({trials} trials)")


if __name__ == "__main__":
    main()
