"""Benchmark parallel-online-minibatch-dp-means variants on synthetic Gaussian data.

Generates ``N`` points in ``D`` dimensions drawn from a well-separated Gaussian
mixture (``--n`` / ``--d`` on the command line), streams them in mini-batches,
and times every variant exposed by
``parallel_online_minibatch_dp_means.solver`` (``minibatch``, ``online``,
``epoc``, ``speculate_only``, ``gemm_epoc``).

Well-separated mixture: clusters mature early and the EPOC speculation stays in
its certified regime, so ``epoc`` is bit-identical to ``online``. Primary metrics
are speedups vs the sequential reference and vs the work-matched
``speculate_only`` frozen-snapshot ablation (no verify/repair):

  online / epoc
  online / speculate_only
  speculate_only / epoc   — isolates verify/repair overhead when R=0

The creation threshold scales with dimension (lambda = 8d) because squared
distances scale linearly with d: within-cluster ~ chi^2(d) ~ d, between-cluster
~ 5000d for these centers. A dimension-independent lambda would silently change
the problem across dimensions — once lambda < d every ordinary point looks like
an outlier, K races to the centroid cap with a fresh count-1 cluster per batch,
and the a priori drift bound is vacuous (L = ln(1 + b/1) >> 1, nothing
certified). With lambda = 8d every dimension solves the same task: recover the
``--true-k`` true clusters.

Same batches for every variant; fresh model each run; mean±std over ``--repeats``.

Examples (matching logs/main/runtime/*.txt)::

    uv run python scripts/benchmark.py --n 10000 --repeats 50 > logs/main/runtime/N1e4_r50.txt 2>&1
    uv run python scripts/benchmark.py --n 100000 --repeats 50 > logs/main/runtime/N1e5_r50.txt 2>&1
    uv run python scripts/benchmark.py --n 1000000 --repeats 50 > logs/main/runtime/N1e6_r50.txt 2>&1

    # Quick spot-check
    uv run python scripts/benchmark.py --n 50000 --d 64 --repeats 5 > logs/main/runtime/spot.txt 2>&1

Full suite (main + ablation): ``bash scripts/run_all_experiments.sh --all``.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
from prettytable import PrettyTable

# ``_ENGINES`` is the solver's variant→engine registry: reading it here keeps
# this benchmark in sync if variants are added or removed there.
from parallel_online_minibatch_dp_means.solver import _ENGINES as _SOLVER_ENGINES
from parallel_online_minibatch_dp_means.solver import MiniBatchPDCDPMeans, MiniBatchVariant
from parallel_online_minibatch_dp_means.validation import run_validation_pass

# Same variant names as run_experiments.METHOD_NAMES.
_VARIANT_ORDER: tuple[MiniBatchVariant, ...] = ("minibatch", "online", "speculate_only", "epoc", "gemm_epoc")
VARIANTS: tuple[MiniBatchVariant, ...] = tuple(v for v in _VARIANT_ORDER if v in _SOLVER_ENGINES)

# Extra ratio columns appended after per-variant timings.
_RATIO_COLS = ("online / epoc", "online / speculate_only", "speculate_only / epoc", "online / gemm_epoc")
_N_RATIO_COLS = len(_RATIO_COLS)

# ---- benchmark defaults ----------------------------------------------------
DEFAULT_N = 100_000
DEFAULT_DIMS = [2, 16, 64, 256, 1024, 2048]
DEFAULT_N_BATCHES = 1024
DEFAULT_TRUE_K = 8
DEFAULT_LAMBDA_PER_DIM = 8.0  # lambda = 8d: above the chi^2(d) noise floor, far below separation
DEFAULT_MAX_CENTROIDS = 32
DEFAULT_REPEATS = 10
DEFAULT_SEED = 42
CENTER_SCALE = 50.0  # true-center spread; sets the between-cluster separation


class BenchmarkConfig:
    """Everything needed to generate data and configure a variant.

    N and D are the two knobs of interest (``--n`` / ``--d``); the rest keep the
    well-separated regime the module docstring describes.
    """

    def __init__(self, *, n_points: int, n_batches: int, true_k: int, lambda_per_dim: float, max_centroids: int, repeats: int, seed: int) -> None:
        if n_points <= 0:
            raise ValueError(f"--n must be positive, got {n_points}")
        if n_batches <= 0 or n_batches > n_points:
            raise ValueError(f"--n-batches must be in [1, N={n_points}], got {n_batches}")
        self.n_points = n_points
        self.n_batches = n_batches
        self.batch_size = n_points // n_batches
        self.true_k = true_k
        self.lambda_per_dim = lambda_per_dim
        self.max_centroids = max_centroids
        self.repeats = repeats
        self.seed = seed


def _make_model(variant: MiniBatchVariant, dim: int, cfg: BenchmarkConfig) -> MiniBatchPDCDPMeans:
    return MiniBatchPDCDPMeans(lambda_=cfg.lambda_per_dim * dim, maximum_centroids=cfg.max_centroids, random_state=cfg.seed, _start_index=3, variant=variant)


def _batches(dim: int, cfg: BenchmarkConfig) -> list[np.ndarray]:
    """N points in ``dim`` dims: ``true_k`` Gaussians, unit within-cluster std,
    centers spread by ``CENTER_SCALE`` (well separated)."""
    rng = np.random.default_rng(cfg.seed)
    true_centers = rng.normal(scale=CENTER_SCALE, size=(cfg.true_k, dim))
    labels = rng.integers(cfg.true_k, size=cfg.n_points)
    points = true_centers[labels] + rng.normal(size=(cfg.n_points, dim))
    bs = cfg.batch_size
    return [points[i : i + bs] for i in range(0, cfg.n_points, bs)]


def _fit(model: MiniBatchPDCDPMeans, batches: list[np.ndarray]) -> float:
    start = time.perf_counter()
    for batch in batches:
        model.partial_fit(batch)
    return time.perf_counter() - start


def _estimate_memory_gb(n_points: int, dim: int) -> float:
    """Conservative estimate of peak memory for ``_batches()`` in GB.

    Peak during ``_batches``: the rng.normal temp, the indexed-centers temp, and
    the final ``points`` array — ~3x N·D·8 bytes — plus 10% overhead.
    """
    return 3.3 * n_points * dim * 8 / (1024**3)


def _available_memory_gb() -> float:
    """Return available system memory in GB from ``/proc/meminfo`` (Linux).

    Returns ``inf`` when the value cannot be read (non-Linux, permissions), so
    the benchmark falls back to trial-and-error.
    """
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])  # "MemAvailable:   12345678 kB"
                    return kb / (1024**2)  # kB → GB
    except (OSError, ValueError, IndexError):
        pass
    return float("inf")


def _fmt_ms(values: np.ndarray) -> str:
    if len(values) > 1:
        return f"{values.mean():7.2f}±{values.std(ddof=1):6.2f}"
    return f"{values.mean():7.2f}       "


def _fmt_ratio(values: np.ndarray) -> str:
    if len(values) > 1:
        return f"{values.mean():5.2f}±{values.std(ddof=1):4.2f}x"
    return f"{values.mean():5.2f}     x"


def run_benchmark(dims: list[int], cfg: BenchmarkConfig, *, skip_validation: bool = False) -> tuple[PrettyTable, PrettyTable | None]:
    table = PrettyTable()
    # Speedups:
    #   online / epoc              — exact parallelization vs sequential
    #   online / speculate_only    — raw parallel frozen-snapshot (no verify/repair)
    #   speculate_only / epoc      — isolates verify/repair overhead (≈1 when R=0)
    #   online / gemm_epoc         — GEMM path (centers ≈ online up to fp)
    table.field_names = ["dim", *(f"{v} (ms)" for v in VARIANTS), *_RATIO_COLS]
    table.align = "r"

    # Validation table (Q1: exactness + certificate) — built when --skip-validation is not set.
    validation_rows: list[dict[str, object]] = []
    _val_table: PrettyTable | None = None

    avail_gb = _available_memory_gb()
    n_dims = len(dims)

    for di, dim in enumerate(dims, start=1):
        # ── memory pre-check (avoid triggering the OS OOM killer) ──────────
        est_gb = _estimate_memory_gb(cfg.n_points, dim)
        print(f"[{di}/{n_dims}] d={dim}  est_mem~{est_gb:.1f}GB (avail {avail_gb:.1f}GB)", flush=True)
        if est_gb > 0.75 * avail_gb:
            print(f"  skip: need ~{est_gb:.1f} GB > 0.75x avail -> NA", flush=True)
            table.add_row([str(dim)] + ["NA"] * (len(VARIANTS) + _N_RATIO_COLS))
            continue

        # ── generate data (safety-net catch if estimate was too low) ───────
        print("  generating batches ...", flush=True)
        t_gen = time.perf_counter()
        try:
            batches = _batches(dim, cfg)
        except MemoryError:
            print(f"  OOM generating data for d={dim} (N={cfg.n_points}) → NA", flush=True)
            table.add_row([str(dim)] + ["NA"] * (len(VARIANTS) + _N_RATIO_COLS))
            continue
        print(f"  data ready ({time.perf_counter() - t_gen:.1f}s, {len(batches)} batches)", flush=True)

        # {variant name -> list of per-repeat fit times (seconds)}
        times: dict[MiniBatchVariant, list[float]] = {v: [] for v in VARIANTS}
        n_var = len(VARIANTS)

        for vi, variant in enumerate(VARIANTS, start=1):
            oom = False
            t_var = time.perf_counter()
            for r in range(cfg.repeats):
                try:
                    model = _make_model(variant, dim, cfg)
                    t = _fit(model, batches)
                    times[variant].append(t)
                except MemoryError:
                    print(f"  OOM at {variant}, d={dim} (N={cfg.n_points}) → NA", flush=True)
                    oom = True
                    break
                # progress every 10 repeats (and always on the last)
                if (r + 1) % 10 == 0 or (r + 1) == cfg.repeats:
                    print(f"  [{vi}/{n_var}] {variant}: {r + 1}/{cfg.repeats}  last={t * 1000:.1f}ms", flush=True)
            if oom:
                times[variant] = []  # discard any partial repeats
            elif times[variant]:
                arr = np.array(times[variant]) * 1000
                print(f"  [{vi}/{n_var}] {variant}: done  {_fmt_ms(arr).strip()} ms  ({time.perf_counter() - t_var:.1f}s)", flush=True)

        # ── build row ──────────────────────────────────────────────────────
        row = [str(dim)]
        for v in VARIANTS:
            if len(times[v]) == 0:
                row.append("NA")
            else:
                row.append(_fmt_ms(np.array(times[v]) * 1000))

        online_t = np.array(times["online"]) if len(times["online"]) > 0 else None
        epoc_t = np.array(times["epoc"]) if len(times["epoc"]) > 0 else None
        speculate_t = np.array(times["speculate_only"]) if len(times.get("speculate_only", [])) > 0 else None
        relaxed_t = np.array(times["gemm_epoc"]) if len(times["gemm_epoc"]) > 0 else None

        def _ratio(num: np.ndarray | None, den: np.ndarray | None) -> str:
            if num is not None and den is not None:
                return _fmt_ratio(num / den)
            return "NA"

        row.append(_ratio(online_t, epoc_t))
        row.append(_ratio(online_t, speculate_t))
        row.append(_ratio(speculate_t, epoc_t))
        row.append(_ratio(online_t, relaxed_t))

        table.add_row(row)
        print(f"  d={dim} row done", flush=True)

        # ── Q1 validation pass (one shared-seed paired fit per dim) ──────────
        if not skip_validation:
            print(f"  [validation] d={dim} ...", flush=True)
            try:
                vresult = run_validation_pass(batches, dim=dim, lambda_per_dim=cfg.lambda_per_dim, max_centroids=cfg.max_centroids, seed=cfg.seed)
                validation_rows.append(vresult)
                print(f"    exactness: epoc {vresult['epoc_identical']}, max|Δμ|_∞={vresult['epoc_max_gap']:.1e}", flush=True)
                print(f"    fp:        max|Δμ|_∞={vresult['relaxed_max_gap']:.1e}, max η={vresult['max_eta']:.1e}", flush=True)
                _ml = f"{vresult['mean_l']:.2f}" if vresult["frac_l_valid"] > 0 else "N/A (L≥1)"
                print(f"    certificate: L<1 on {vresult['frac_l_valid'] * 100:.1f}% batches, mean L={_ml}, mean cert={vresult['mean_certified']:.2f}, mean repairs={vresult['mean_repairs']:.2f}, max repairs={vresult['max_repairs']}", flush=True)
            except MemoryError:
                print(f"    OOM during validation d={dim} → NA", flush=True)
                validation_rows.append({"dim": dim, "oom": True})

    # ── Build validation summary table ──────────────────────────────────────
    if not skip_validation and validation_rows:
        _val_table = PrettyTable()
        _val_table.field_names = ["dim", "epoc exact", "max |Δμ|∞ gemm_epoc", "max η", "frac L<1", "mean L", "mean cert", "mean repairs", "max repairs"]
        _val_table.align = "r"
        for vr in validation_rows:
            if vr.get("oom"):
                _val_table.add_row([str(vr["dim"])] + ["NA"] * (len(_val_table.field_names) - 1))
            else:
                _ml = f"{vr['mean_l']:.2f}" if vr["frac_l_valid"] > 0 else "N/A"
                _val_table.add_row([str(vr["dim"]), vr["epoc_identical"], f"{vr['relaxed_max_gap']:.1e}", f"{vr['max_eta']:.1e}", f"{vr['frac_l_valid'] * 100:.1f}%", _ml, f"{vr['mean_certified']:.2f}", f"{vr['mean_repairs']:.2f}", str(vr["max_repairs"])])

    return table, _val_table


def _parse_args(argv: list[str] | None = None) -> tuple[list[int], BenchmarkConfig]:
    parser = argparse.ArgumentParser(description="Benchmark the mini-batch DP-Means variants on synthetic Gaussian data.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="number of Gaussian data points (N)")
    parser.add_argument("--d", type=int, nargs="+", default=DEFAULT_DIMS, metavar="D", help="feature dimension(s) (D); pass several to sweep")
    parser.add_argument("--true-k", type=int, default=DEFAULT_TRUE_K, help="number of true Gaussian clusters")
    parser.add_argument("--n-batches", type=int, default=DEFAULT_N_BATCHES, help="number of mini-batches to split N into")
    parser.add_argument("--lambda-per-dim", type=float, default=DEFAULT_LAMBDA_PER_DIM, help="creation threshold per dimension (lambda = lambda_per_dim * D)")
    parser.add_argument("--maximum-centroids", type=int, default=DEFAULT_MAX_CENTROIDS, help="hard cap on codebook size K")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="timing repeats per variant (mean±std)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--skip-validation", action="store_true", default=False, help="skip the Q1 exactness + certificate validation pass (timing only)")
    args = parser.parse_args(argv)

    cfg = BenchmarkConfig(n_points=args.n, n_batches=args.n_batches, true_k=args.true_k, lambda_per_dim=args.lambda_per_dim, max_centroids=args.maximum_centroids, repeats=args.repeats, seed=args.seed)
    return args.d, cfg, args.skip_validation


def main(argv: list[str] | None = None) -> None:
    dims, cfg, skip_validation = _parse_args(argv)

    # Ensure output appears promptly even when piped (e.g. to ``tee``).
    # Without this a process killed by the OS OOM killer loses everything
    # still sitting in the stdio buffer.
    with contextlib.suppress(OSError, AttributeError):
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    print(f"\n== parallel-online-minibatch-dp-means benchmark  N={cfg.n_points}  K={cfg.true_k}  batch={cfg.batch_size}  {cfg.repeats} runs ==")
    print(f"dims={dims}")
    print("Speedups vs the sequential online reference (>1 = faster):")
    print("  online / epoc          exact, bit-identical parallelization")
    print("  online / gemm_epoc  fastest path (GEMM); centers equal online up to fp rounding\n")

    timing_table, val_table = run_benchmark(dims, cfg, skip_validation=skip_validation)

    print(timing_table)

    if val_table is not None:
        print()
        print("== Q1 exactness & certificate (one shared-seed paired fit per row)")
        print("   epoc exact:  bit-identical batch agreement vs online")
        print("   max |Δμ|∞:  largest center-coordinate gap (gemm_epoc vs online) across all batches")
        print("   max η:      per-distance GEMM rounding bound (Lemma 5.8); 0 when no BLAS")
        print("   L = ln(1 + b / min_k n_k^0):  when L < 1 the a priori drift bound is valid (Proposition 5.7)")
        print("   certified:  fraction of points excused from verification (Corollary 5.8)")
        print()
        print(val_table)


if __name__ == "__main__":
    main()
