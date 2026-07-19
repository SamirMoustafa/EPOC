"""Lemma (lem:gemm) -- GEMM distance rounding.

Claim: With M^2 = max(max_i ||x_i||^2, max_k ||mu_k^0||^2) and unit roundoff eps,
the GEMM-computed squared distance s~_ik = max(fl(||x||^2 - 2 x.mu + ||mu||^2), 0)
satisfies
    |s~_ik - ||x_i - mu_k^0||^2| <= eta^2 := C_g d eps M^2,
with the implementation constant (Appendix sec:gemm-rounding)
eta^2 = 8(d+4) eps M^2. Consequently the computed distance
d~_ik = sqrt(s~_ik) satisfies |d~_ik - d_ik| <= eta.

Test: in float32 (so rounding error is measurable against a float64 "exact"
reference), compute squared distances via the GEMM expansion and compare against
the exact per-pair squared distance. Assert the error bound eta^2 holds for
every pair, and that the sqrt distances obey |d~ - d| <= eta. High-dimensional,
large-magnitude inputs stress the bound.
"""

import numpy as np


def gemm_sqdist_f32(X, M):
    """||x-mu||^2 via ||x||^2 - 2 x.mu + ||mu||^2 as a GEMM, in float32, clamped."""
    Xf = X.astype(np.float32)
    Mf = M.astype(np.float32)
    xn = (Xf * Xf).sum(1, dtype=np.float32)  # (b,)
    mn = (Mf * Mf).sum(1, dtype=np.float32)  # (K,)
    cross = Xf @ Mf.T  # (b, K) GEMM
    s = xn[:, None] - np.float32(2.0) * cross + mn[None, :]
    return np.maximum(s, np.float32(0.0))


def exact_sqdist_f64(X, M):
    return ((X[:, None, :] - M[None, :, :]) ** 2).sum(2)  # float64 reference


def main():
    rng = np.random.default_rng(27)
    eps = np.finfo(np.float32).eps  # unit roundoff for float32
    trials = 2000
    worst_ratio = 0.0
    for t in range(trials):
        d = int(rng.integers(2, 256))
        b = int(rng.integers(1, 40))
        K = int(rng.integers(1, 20))
        scale = float(rng.uniform(0.5, 10.0))
        X = (rng.normal(size=(b, d)) * scale).astype(np.float64)
        Mc = (rng.normal(size=(K, d)) * scale).astype(np.float64)

        M2 = max(
            float((X**2).sum(1).max()),
            float((Mc**2).sum(1).max()),
        )
        eta2 = 8.0 * (d + 4) * eps * M2  # implementation choice from the lemma

        s_gemm = gemm_sqdist_f32(X, Mc).astype(np.float64)
        s_exact = exact_sqdist_f64(X, Mc)

        err = np.abs(s_gemm - s_exact)
        assert np.all(err <= eta2 + 1e-6 * eta2), f"squared-distance error exceeds eta^2 trial {t}: max err={err.max()}, eta^2={eta2}"
        worst_ratio = max(worst_ratio, float(err.max() / (eta2 + 1e-30)))

        # distance form: |d~ - d| <= eta
        eta = np.sqrt(eta2)
        d_gemm = np.sqrt(s_gemm)
        d_exact = np.sqrt(s_exact)
        assert np.all(np.abs(d_gemm - d_exact) <= eta + 1e-6 * eta), f"distance error exceeds eta trial {t}"
    print(f"OK  lem:gemm  ({trials} trials; worst err/eta^2 = {worst_ratio:.2e})")


if __name__ == "__main__":
    main()
