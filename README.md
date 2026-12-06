# EPOC: Exact Parallel Online Clustering

Parallel online mini-batch DP-Means that reproduces the sequential *Online* clustering trajectory exactly.

Points arrive in batches. The sequential reference, **Online**, assigns each point of a batch to its nearest centroid, updates that centroid before the next point, and after the batch opens at most one new centroid when the farthest point lies more than `lambda_` from the codebook. Each assignment depends on all earlier ones, so the batch cannot be labeled in parallel directly.

**EPOC** labels the whole batch in parallel against a frozen snapshot, reconstructs the centroid states those labels would induce, verifies every label against its reconstructed state, and repairs the earliest mismatch until none is left. The result is the Online trajectory, bit for bit, under a fixed floating-point configuration. **GEMM-EPOC** does the speculation with matrix multiplication and keeps verified-label semantics under explicit rounding bounds.

> Samir Moustafa. 2027. *EPOC: Exact Parallel Online Clustering.* In Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27). https://doi.org/10.1145/3862868.3871120

## Variants

| `variant=` | What it is | Relation to `online` |
| --- | --- | --- |
| `"online"` | Sequential reference (MacQueen update, delayed creation) | the reference |
| `"epoc"` | Parallel speculate, verify, repair | bit-identical |
| `"gemm_epoc"` | GEMM speculation, rounding-aware certificates | equal up to floating-point rounding |
| `"speculate_only"` | EPOC without verify/repair (the "NoRepair" ablation) | not equal in general |

## Install

You need Python 3.10 to 3.12 and a C++17 compiler with OpenMP (on macOS: `brew install libomp`). A BLAS library is optional: the build uses Apple Accelerate on macOS, or MKL or OpenBLAS when `pkg-config` finds them. `build/setup.log` records what the build picked.

```bash
git clone https://github.com/SamirMoustafa/EPOC.git
cd EPOC
uv sync                  # or: pip install .
```

The extension is built with `-O3` and without `-ffast-math`. Keep it that way: the exactness guarantee of `epoc` assumes IEEE semantics.

## Quick start

```python
import numpy as np
from parallel_online_minibatch_dp_means import MiniBatchPDCDPMeans

dim = 64
rng = np.random.default_rng(0)
means = rng.normal(scale=50.0, size=(4, dim))  # data around four well-separated centers
batches = [means[rng.integers(4, size=512)] + rng.normal(size=(512, dim)) for _ in range(20)]

kwargs = dict(lambda_=8.0 * dim, maximum_centroids=32, random_state=0)
online = MiniBatchPDCDPMeans(variant="online", **kwargs)
epoc = MiniBatchPDCDPMeans(variant="epoc", **kwargs)

for batch in batches:
    online.partial_fit(batch)
    epoc.partial_fit(batch)

assert np.array_equal(online.cluster_centers_, epoc.cluster_centers_)  # bit-identical
print(len(epoc.cluster_centers_), "clusters")
labels = epoc.predict(batches[0])
print(epoc.repair_history_)      # repairs per batch
print(epoc.certified_history_)   # share of points the drift certificate let EPOC skip
```

`fit(instance, config)` runs a whole sequence of batches and returns the labels after every batch.

## Diagnostics

`epoc`, `gemm_epoc`, and `speculate_only` record one value per processed batch:

| Property | Meaning |
| --- | --- |
| `repair_history_` | repairs in that batch |
| `certified_history_` | share of points certified by the a priori drift bound (Prop. 4.12, Cor. 4.13) |
| `load_history_` | load factor `L = ln(1 + b / min_k n_k)`; the bound needs `L < 1` |
| `drift_history_` | a priori drift bound; `-1.0` if invalid |
| `eta_history_` | GEMM rounding bound (`gemm_epoc` only, Lemma 4.16) |

`parallel_online_minibatch_dp_means.validation.run_validation_pass` fits `online`, `epoc`, and `gemm_epoc` on the same batches and reports per-batch agreement.

## Threads

The engines use OpenMP; set `OMP_NUM_THREADS`. For `gemm_epoc` set `OPENBLAS_NUM_THREADS=1` (or `MKL_NUM_THREADS=1`) so BLAS does not compete with OpenMP, as in the paper's experiments.

## Tests

```bash
uv run pytest tests/                # epoc == online (bit for bit), gemm_epoc == online (rounding), ablation, histories
uv run python proofs/run_all.py     # numerical checks of the lemmas and propositions of Appendix A
```

## Reproducing the paper

This branch holds the implementation only. The experiments, baselines, logs, and scripts behind every table and figure of the paper are on the [`paper-kdd27`](https://github.com/SamirMoustafa/EPOC/tree/paper-kdd27) branch.

## Citation

```bibtex
@inproceedings{moustafa2027epoc,
  author    = {Moustafa, Samir},
  title     = {{EPOC}: Exact Parallel Online Clustering},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871120}
}
```
