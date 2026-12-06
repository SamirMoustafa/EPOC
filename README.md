# EPOC: Exact Parallel Online Clustering

Parallel online mini-batch DP-Means that reproduces the sequential clustering trajectory up to floating-point rounding.

Points arrive in batches. The sequential algorithm assigns each point of a batch to its nearest centroid, updates that centroid before the next point, and after the batch opens at most one new centroid when the farthest point lies more than `lambda_` from the codebook. Each assignment depends on all earlier ones, so the batch cannot be labeled in parallel directly.

**EPOC** labels the whole batch in parallel against a frozen snapshot, with distances from one matrix multiplication (GEMM). A drift certificate marks the labels that provably cannot change. The remaining labels are verified against centroid states reconstructed on demand, and the earliest mismatch is repaired until none is left. Certified labels equal the sequential labels under explicit rounding bounds, and the centroids agree with the sequential trajectory up to floating-point rounding (in the paper's experiments the largest gap is between 2.3e-13 and 8.8e-12). They are not bit-identical to a sequential run.

> Samir Moustafa. 2027. *EPOC: Exact Parallel Online Clustering.* In Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27). https://doi.org/10.1145/3862868.3871120

## Install

You need Python 3.10 or newer and a C++17 compiler with OpenMP (on macOS: `brew install libomp`). The GEMM step uses Apple Accelerate on macOS, or MKL or OpenBLAS when `pkg-config` finds them. Without a BLAS library the build falls back to plain loops, which is slower. `build/setup.log` records what the build picked.

With [uv](https://docs.astral.sh/uv/), straight from GitHub:

```bash
uv add git+https://github.com/SamirMoustafa/EPOC          # add to a uv project
uv pip install git+https://github.com/SamirMoustafa/EPOC  # or install into the active environment
```

To work on the code:

```bash
git clone https://github.com/SamirMoustafa/EPOC.git
cd EPOC
uv sync                  # or: pip install -e .
```

The extension is built with `-O3` and without `-ffast-math`. Keep it that way: the rounding bounds assume IEEE semantics.

## Quick start

```python
import numpy as np
from epoc import EPOC

dim = 64
rng = np.random.default_rng(0)
means = rng.normal(scale=50.0, size=(4, dim))  # data around four well-separated centers
batches = [means[rng.integers(4, size=512)] + rng.normal(size=(512, dim)) for _ in range(20)]

model = EPOC(lambda_=8.0 * dim, maximum_centroids=32, random_state=0)
for batch in batches:
    model.partial_fit(batch)

print(len(model.cluster_centers_), "clusters")
labels = model.predict(batches[0])
print(model.repair_history_)      # repairs per batch
print(model.certified_history_)   # share of points the drift certificate exempted from verification
```

`fit(instance, EPOCConfig(...))` runs a whole sequence of batches and returns the labels after every batch.

## Diagnostics

The model records one value per processed batch:

| Property | Meaning |
| --- | --- |
| `repair_history_` | repairs in that batch |
| `certified_history_` | share of points certified by the a priori drift bound (Prop. 4.12, Cor. 4.17) |
| `load_history_` | load factor `L = ln(1 + b / min_k n_k)`; the bound needs `L < 1` |
| `drift_history_` | a priori drift bound; `-1.0` if invalid |
| `eta_history_` | GEMM rounding bound (Lemma 4.16); `0.0` without BLAS |

## Threads

EPOC uses OpenMP; set `OMP_NUM_THREADS`. Set `OPENBLAS_NUM_THREADS=1` (or `MKL_NUM_THREADS=1`) so BLAS does not compete with OpenMP, as in the paper's experiments.

## Tests

```bash
uv run pytest tests/
```

The suite checks EPOC against a plain-NumPy sequential reference (`tests/sequential_reference.py`) to 1e-10, in a regime where no repair fires and in one where many do, and checks the per-batch histories. NumPy rounds differently from the compiled code in the last bit, so these comparisons hold up to rounding.

## Reproducing the paper

The `main` branch of this repository holds the GEMM-EPOC implementation only. The [`paper-kdd27`](https://github.com/SamirMoustafa/EPOC/tree/paper-kdd27) branch holds the experiments, baselines, logs, and scripts behind every table and figure of the paper. It also holds the replay-exact engine that is bit-identical to the sequential run, the compiled sequential reference (`cpp/online_solver.cpp`), the NoRepair ablation, the bit-for-bit tests, and the numerical checks of the proofs (`proofs/`).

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

## License

MIT. See [LICENSE](https://github.com/SamirMoustafa/EPOC/blob/main/LICENSE).
