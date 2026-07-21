# EPOC: Exact Parallel Online Clustering

Parallel online mini-batch DP-Means that preserves the sequential *Online* clustering trajectory.

EPOC assigns a batch in parallel against frozen centroids, verifies against reconstructed prefix states, and repairs mismatches so the exact variant matches sequential Online bit-for-bit; GEMM-EPOC matches up to floating-point rounding.

## Clustering trajectories

| Method | Animation |
|--------|-----------|
| Online | ![Online](plot/Online_solution.gif) |
| MiniBatch PDC-DP | ![MiniBatch PDC-DP](plot/MiniBatch_PDC-DP_solution.gif) |
| EPOC | ![EPOC](plot/EPOC_solution.gif) |
| GEMM-EPOC | ![GEMM-EPOC](plot/GEMM-EPOC_solution.gif) |
