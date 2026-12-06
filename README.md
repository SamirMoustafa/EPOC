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

## Metrics

`metric` selects the distance that `lambda_` thresholds. `lambda_` is in the units of that distance.

| `metric` | `lambda_` thresholds | What is guaranteed |
| --- | --- | --- |
| `"euclidean"` (default) | squared Euclidean distance `‖x − c‖²` | Everything in the paper. Certified labels equal the sequential labels under explicit rounding bounds, and the centroids agree with the sequential trajectory up to rounding. |
| `"cosine"` | cosine distance `1 − cos θ`, accepted in `[1e-9, 2)` | Every point is verified against reconstructed centroid states, so labels and centroids agree with the sequential cosine trajectory up to rounding. The test suite checks this. The paper proves the drift certificate for squared Euclidean distance only, so none runs here: no point skips verification, `certified_history_` is 0 (1 while there is a single centroid), and `load_history_` and `drift_history_` are -1.0. |

```python
model = EPOC(lambda_=0.3, maximum_centroids=64, metric="cosine")  # open a centroid beyond 1 − cos θ = 0.3
for batch in batches:
    model.partial_fit(batch)
labels = model.predict(batches[0])
```

With `"cosine"`, rows are scaled to unit length on the way in, so only their direction counts. A cluster keeps the sum of its rows, and `cluster_centers_` holds the unit direction of that sum. A point joins the centroid with the largest dot product. A cluster whose rows cancel exactly has no direction: its centroid is the zero vector until a row joins it, and a sum that nearly cancels has a direction that depends on summation order. A zero row has no direction and raises `ValueError`. So does a `lambda_` outside `[1e-9, 2)`: cosine distance never exceeds 2, so a squared-Euclidean value such as `8 * dim` would silently give one cluster.

Every metric rejects a batch that is not a finite 2-D array with the dimension of the first batch (`ValueError`). A rejected batch leaves the model unchanged.

### Adding a metric

A metric is a `Metric` entry in [`epoc/metrics.py`](epoc/metrics.py): its name, the native kernel to run, what `lambda_` thresholds, and a row-wise `prepare` step.

- **Preprocessing metric.** If the distance becomes squared Euclidean after a row-wise map (for example the Hellinger distance after `sqrt`), set `kernel="euclidean"` and write `prepare`. The Euclidean guarantees apply to the mapped rows. No C++ is needed.
- **Native metric.** Otherwise add a kernel to `cpp/gemm_epoc_solver.cpp`: an enumerator in `Metric` and its hooks, listed under "Metrics" in the file header. The cosine hooks are the template. Leave the drift certificate off until it is proven for the new distance.

Then list the metric in `METRICS`, add a reference case to `tests/sequential_reference.py` and its `lambda_` values to `METRIC_LAMBDAS` in `tests/test_equivalence.py`, and state in the table above what is guaranteed.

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

The suite checks EPOC against a plain-NumPy sequential reference (`tests/sequential_reference.py`) to 1e-10 for every metric, in a regime where no repair fires and in one where many do. It also checks the per-batch histories, the cosine corner cases (row scale, extreme magnitudes, cancelling sums, duplicates) and the input checks. NumPy rounds differently from the compiled code in the last bit, so these comparisons hold up to rounding.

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
