"""Lemma (lem:order) -- Order-invariance of updates.

Claim: For any ordering j_1..j_m of the points assigned to centroid k, the
online update recursion

    mu^(i) = (1 - 1/(n0+i)) mu^(i-1) + (1/(n0+i)) x_{j_i}

terminates at the order-independent closed form

    mu^(m) = (n0 mu0 + sum_i x_{j_i}) / (n0 + m).

In particular, the final centroid depends on the assignments only through the
set of assigned points, not their order.

Test: for many random (n0, mu0, point-set), run the recursion under many random
orderings and check (a) every ordering yields the same terminal centroid, and
(b) that terminal centroid equals the closed form.
"""

import numpy as np


def recursion(mu0, n0, points_in_order):
    """Apply the online update Eq. (2) to points in the given order."""
    mu = np.array(mu0, dtype=np.float64)
    for i, x in enumerate(points_in_order, start=1):
        n = n0 + i
        mu = (1.0 - 1.0 / n) * mu + (1.0 / n) * x
    return mu


def closed_form(mu0, n0, points):
    pts = np.asarray(points, dtype=np.float64)
    return (n0 * np.asarray(mu0) + pts.sum(axis=0)) / (n0 + len(pts))


def main():
    rng = np.random.default_rng(0)
    trials = 3000
    for t in range(trials):
        d = int(rng.integers(1, 6))
        m = int(rng.integers(1, 10))
        n0 = int(rng.integers(1, 50))
        mu0 = rng.normal(size=d)
        points = rng.normal(size=(m, d))

        cf = closed_form(mu0, n0, points)

        # (a) order-invariance: compare several random permutations
        base = recursion(mu0, n0, points)
        for _ in range(6):
            perm = rng.permutation(m)
            mu_perm = recursion(mu0, n0, points[perm])
            assert np.allclose(mu_perm, base, atol=1e-9), f"order dependence at trial {t}: {mu_perm} vs {base}"
        # (b) terminal == closed form
        assert np.allclose(base, cf, atol=1e-9), f"recursion != closed form at trial {t}: {base} vs {cf}"
    print(f"OK  lem:order  ({trials} trials)")


if __name__ == "__main__":
    main()
