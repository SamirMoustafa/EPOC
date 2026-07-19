#!/usr/bin/env python3
"""Staged hyperparameter sweep for run_experiments methods.

Tune on **validation** NMI; re-run the winner on **test** with
``--random-states`` (default 0..9) as mean±std.

λ-methods: log-grid λ (cheap probe knobs; subset train if large) → rescore
top-3 on full train → polish discrete knobs. Tiny grids (kmeans /
minibatch_kmeans): enumerate. Bounds live in ``datasets.py``.
Per-method wall clock: ``METHOD_SWEEP_TIMEOUT_S`` (default 3h).

    uv run python scripts/sweep_hyperparams.py --dataset gauss_2d > logs/gauss_2d.txt 2>&1
    uv run python scripts/sweep_hyperparams.py --dataset mnist --n-lambda 16 > logs/mnist.txt 2>&1
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if "OPENBLAS_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = str(min(os.cpu_count() or 1, 16))
if "MKL_NUM_THREADS" not in os.environ:
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from prettytable import PrettyTable

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from datasets import DatasetConfig, get_config, list_datasets, load_dataset
from run_experiments import METHOD_NAMES, MethodTimeoutError, run_method

DACE_PROCESSES = max(2, min(4, os.cpu_count() or 2))
DEFAULT_RERUN_RANDOM_STATES = tuple(range(10))
METHOD_SWEEP_TIMEOUT_S = 3 * 3600
TRIAL_TIMEOUT_S = 900.0
PROBE_TRAIN_N, PROBE_FRACTION = 80_000, 0.25
FAST_METHODS = frozenset({"kmeans", "minibatch_kmeans"})
RESULT_KEYS = frozenset({"nmi", "k", "elapsed_ms", "nmi_mean", "nmi_std", "k_mean", "k_std", "elapsed_mean_ms", "elapsed_std_ms"})


class MethodSweepTimeoutError(TimeoutError):
    pass


def _ms(t0: float) -> float:
    return round((time.monotonic() - t0) * 1000, 1)


def _resolve(val, cfg: DatasetConfig):
    return val(cfg) if callable(val) else val


def _args(cfg: DatasetConfig, **kw):
    base = {"data_seed": cfg.data_seed, "random_state": 42, "lambda_": 25.0, "n_clusters": cfg.n_clusters, "max_iter": 100, "n_init": 10, "batch_size": cfg.batch_size, "processes": DACE_PROCESSES, "maximum_centroids": 64, "permute_order": True}
    base.update(kw)
    return argparse.Namespace(**base)


@dataclass(frozen=True)
class Space:
    fixed: dict = field(default_factory=dict)
    secondary: dict = field(default_factory=dict)
    has_lambda: bool = False
    probe: dict = field(default_factory=dict)


SPACES: dict[str, Space] = {
    "kmeans": Space(fixed={"n_clusters": lambda c: c.n_clusters, "random_state": 42}, secondary={"n_init": (5, 10), "max_iter": (50, 100)}),
    "minibatch_kmeans": Space(fixed={"n_clusters": lambda c: c.n_clusters, "max_iter": 50, "n_init": 5, "random_state": 42}, secondary={"batch_size": lambda c: c.large_batch}),
    # DP family: polish only cheap knobs that moved NMI (no max_iter=200, no n_init grid).
    "dp_means": Space(fixed={"random_state": 42}, has_lambda=True, probe={"max_iter": 50, "permute_order": True}, secondary={"max_iter": (50, 100), "permute_order": (True, False)}),
    "dc_dp_means": Space(has_lambda=True, probe={"max_iter": 50}, secondary={"max_iter": (50, 100)}),
    "p_dp_means": Space(fixed={"processes": 1, "max_iter": 3}, has_lambda=True),
    "pdc_dp_means": Space(fixed={"n_init": 5}, has_lambda=True, probe={"max_iter": 50}, secondary={"max_iter": (50, 100)}),
    "dace": Space(fixed={"processes": DACE_PROCESSES, "max_iter": lambda c: c.dace_max_iter}, has_lambda=True),
    "dace_pdc_dp_means": Space(fixed={"processes": DACE_PROCESSES, "max_iter": lambda c: c.dace_max_iter}, has_lambda=True),
    "minibatch_pdc_dp_means": Space(fixed={"n_init": 1}, has_lambda=True, probe={"max_iter": 50, "batch_size": lambda c: c.batch_size}, secondary={"batch_size": lambda c: c.large_batch, "max_iter": (50, 100)}),
    "online": Space(has_lambda=True, probe={"batch_size": lambda c: c.batch_size, "maximum_centroids": 64}, secondary={"batch_size": lambda c: c.large_batch, "maximum_centroids": lambda c: c.max_centroids}),
    "gemm_epoc": Space(has_lambda=True, probe={"batch_size": lambda c: c.batch_size, "maximum_centroids": 64}, secondary={"batch_size": lambda c: c.large_batch, "maximum_centroids": lambda c: c.max_centroids}),
}


class Session:
    def __init__(self, cfg: DatasetConfig, data_seed: int, *, method_timeout_s: float | None = METHOD_SWEEP_TIMEOUT_S):
        self.cfg, self.data_seed, self.method_timeout_s = cfg, data_seed, method_timeout_s
        self._started: float | None = None
        self._cache: dict[tuple[int, float], object] = {}

    def begin_method(self) -> None:
        self._started = time.monotonic()

    def remaining_s(self) -> float | None:
        if self.method_timeout_s is None or self._started is None:
            return None
        return self.method_timeout_s - (time.monotonic() - self._started)

    def check_method_timeout(self, method: str) -> None:
        rem = self.remaining_s()
        if rem is not None and rem <= 0:
            raise MethodSweepTimeoutError(f"{method} sweep exceeded {self.method_timeout_s:.0f}s ({self.method_timeout_s / 3600:.1f}h) limit")

    def dataset(self, batch_size: int | None = None, train_fraction: float = 1.0):
        bs = int(batch_size if batch_size is not None else self.cfg.batch_size)
        key = (bs, float(train_fraction))
        if key not in self._cache:
            self._cache[key] = load_dataset(self.cfg.name, seed=self.data_seed, batch_size=bs, train_fraction=train_fraction, subsample_seed=42)
        return self._cache[key]

    def trial(self, method: str, *, train_fraction: float = 1.0, **params) -> dict | None:
        self.check_method_timeout(method)
        bs = int(params.get("batch_size", self.cfg.batch_size))
        rem = self.remaining_s()
        if method in FAST_METHODS:
            timeout_s = None
        elif rem is None:
            timeout_s = TRIAL_TIMEOUT_S
        else:
            timeout_s = min(TRIAL_TIMEOUT_S, rem)
            if timeout_s <= 0:
                raise MethodSweepTimeoutError(f"{method} sweep exceeded {self.method_timeout_s:.0f}s ({self.method_timeout_s / 3600:.1f}h) limit")
        t0 = time.monotonic()
        try:
            nmi, k = run_method(method, self.dataset(bs, train_fraction=train_fraction), _args(self.cfg, data_seed=self.data_seed, **params), eval_split="val", timeout_s=timeout_s)
            row = {**params, "nmi": nmi, "k": k, "elapsed_ms": _ms(t0)}
            print(f"{method} {params} -> val NMI={nmi:.4f} K={k} ({row['elapsed_ms']:.0f}ms)", flush=True)
            return row
        except MethodSweepTimeoutError:
            raise
        except Exception as exc:
            print(f"SKIP {method} {params} -> {exc}", flush=True)
            return None


def best(rows: list[dict]) -> dict:
    ok = [r for r in rows if "nmi" in r]
    if not ok:
        raise RuntimeError("no successful trials")
    return max(ok, key=lambda r: float(r["nmi"]))


def _map(d: dict, cfg: DatasetConfig) -> dict:
    return {k: _resolve(v, cfg) for k, v in d.items()}


def _secondary_combos(space: Space, cfg: DatasetConfig) -> list[dict]:
    if not space.secondary:
        return [{}]
    keys = list(space.secondary)
    vals = []
    for k in keys:
        raw = _resolve(space.secondary[k], cfg)
        vals.append(tuple(raw) if isinstance(raw, (list, tuple)) else (raw,))
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*vals)]


def sweep_method(sess: Session, method: str, *, n_lambda: int = 12) -> dict:
    space, fixed, rows = SPACES[method], _map(SPACES[method].fixed, sess.cfg), []

    def run_many(param_list: list[dict], *, train_fraction: float = 1.0, tag: str) -> list[dict]:
        print(f"{method} {tag} ({len(param_list)} configs, train_fraction={train_fraction:g}) ...", flush=True)
        out = []
        for params in param_list:
            row = sess.trial(method, train_fraction=train_fraction, **params)
            if row is not None:
                out.append(row)
                rows.append(row)
        return out

    try:
        if not space.has_lambda:
            return best(run_many([{**fixed, **sec} for sec in _secondary_combos(space, sess.cfg)], tag="grid"))
        probe = _map(space.probe, sess.cfg)
        frac = PROBE_FRACTION if len(sess.dataset().train_x) >= PROBE_TRAIN_N else 1.0
        lambs = [float(x) for x in np.geomspace(sess.cfg.lambda_min, sess.cfg.lambda_max, n_lambda)]
        stage_a = run_many([{**fixed, **probe, "lambda_": lam} for lam in lambs], train_fraction=frac, tag=f"λ-grid {sess.cfg.lambda_min:g}..{sess.cfg.lambda_max:g}")
        top = sorted(stage_a, key=lambda r: r["nmi"], reverse=True)[:3]
        stage_b = run_many([{**fixed, **probe, "lambda_": r["lambda_"]} for r in top], tag="λ-rescore") if top else []
        if not stage_b:
            # Full-train rescore all failed/timed out — polish would too; keep probe winner.
            print(f"{method} skip polish — no full-train λ-rescore success; using probe best", flush=True)
            return best(stage_a)
        best_lam = best(stage_b)["lambda_"]
        stage_c = run_many([{**fixed, "lambda_": best_lam, **sec} for sec in _secondary_combos(space, sess.cfg)], tag="polish")
        return best(stage_c or stage_b)
    except MethodSweepTimeoutError:
        if rows:
            print(f"TIMEOUT {method} mid-sweep — keeping best of {len(rows)} trials", flush=True)
            return best(rows)
        raise


def rerun_best(sess: Session, method: str, row: dict, random_states: tuple[int, ...]) -> dict:
    params = {k: v for k, v in row.items() if k not in RESULT_KEYS and k != "random_state"}
    dataset = sess.dataset(int(params.get("batch_size", sess.cfg.batch_size)))
    nmis, ks, elapsed = [], [], []
    for rs in random_states:
        sess.check_method_timeout(method)
        rem = sess.remaining_s()
        # Fast sklearn methods: never fork — post-OpenBLAS fork deadlocks look like a hang.
        if method in FAST_METHODS:
            timeout_s = None
        elif rem is None:
            timeout_s = TRIAL_TIMEOUT_S
        else:
            timeout_s = min(TRIAL_TIMEOUT_S, rem)
            if timeout_s <= 0:
                raise MethodSweepTimeoutError(f"{method} sweep exceeded {sess.method_timeout_s:.0f}s ({sess.method_timeout_s / 3600:.1f}h) limit")
        print(f"  rerun rs={rs} ...", flush=True)
        t0 = time.monotonic()
        try:
            nmi, k = run_method(method, dataset, _args(sess.cfg, data_seed=sess.data_seed, random_state=rs, **params), eval_split="test", timeout_s=timeout_s)
        except MethodTimeoutError as exc:
            print(f"  SKIP rerun rs={rs} -> {exc}", flush=True)
            continue
        nmis.append(nmi)
        ks.append(k)
        elapsed.append(_ms(t0))
        print(f"  rerun rs={rs} -> test NMI={nmi:.4f} K={k} ({elapsed[-1]:.0f}ms)", flush=True)
    if not nmis:
        raise RuntimeError(f"{method}: all test reruns failed")
    out = dict(row)
    nmi_std = float(np.std(nmis, ddof=1)) if len(nmis) > 1 else 0.0
    k_std = float(np.std(ks, ddof=1)) if len(ks) > 1 else 0.0
    el_std = round(float(np.std(elapsed, ddof=1)), 1) if len(elapsed) > 1 else 0.0
    out.update(nmi_mean=float(np.mean(nmis)), nmi_std=nmi_std, k_mean=float(np.mean(ks)), k_std=k_std, elapsed_mean_ms=round(float(np.mean(elapsed)), 1), elapsed_std_ms=el_std)
    return out


def _fmt(row: dict, mean_k: str, std_k: str, fb: str, p: int) -> str:
    return f"{row[mean_k]:.{p}f}+-{row[std_k]:.{p}f}" if mean_k in row else f"{row[fb]:.{p}f}"


def print_results_table(methods: list[str], results: dict[str, dict], *, title: str = "SUMMARY") -> None:
    table = PrettyTable()
    table.field_names = ["Method", "NMI", "K", "lambda", "batch", "max_iter", "n_init", "processes", "max_centroids", "permute", "time(ms)"]
    table.align["Method"] = "l"
    for col in table.field_names[1:]:
        table.align[col] = "r"
    for name in methods:
        r = results[name]
        lam = f"{r['lambda_']:g}" if "lambda_" in r else ""
        cells = [name, _fmt(r, "nmi_mean", "nmi_std", "nmi", 4), _fmt(r, "k_mean", "k_std", "k", 1), lam]
        cells += [r.get(k, "") for k in ("batch_size", "max_iter", "n_init", "processes", "maximum_centroids", "permute_order")]
        cells.append(_fmt(r, "elapsed_mean_ms", "elapsed_std_ms", "elapsed_ms", 0))
        table.add_row(cells)
    print(f"\n=== {title} ===\n{table}\n", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list_datasets())
    p.add_argument("--data-seed", type=int, default=None)
    p.add_argument("--from", dest="start_from", choices=METHOD_NAMES, metavar="METHOD")
    p.add_argument("--random-states", type=int, nargs="+", default=list(DEFAULT_RERUN_RANDOM_STATES), metavar="RS")
    p.add_argument("--no-rerun", action="store_true")
    p.add_argument("--n-lambda", type=int, default=None, metavar="N", help="λ log-grid points (default: 12)")
    p.add_argument("--n-trials", type=int, default=None, metavar="N", help="alias for --n-lambda")
    p.add_argument("--method-timeout-s", type=float, default=METHOD_SWEEP_TIMEOUT_S, metavar="SEC")
    args = p.parse_args()

    n_lambda = args.n_lambda if args.n_lambda is not None else args.n_trials if args.n_trials is not None else 12
    cfg = get_config(args.dataset)
    data_seed = args.data_seed if args.data_seed is not None else cfg.data_seed
    methods = list(METHOD_NAMES)
    if args.start_from:
        methods = methods[methods.index(args.start_from) :]
    method_timeout_s = None if args.method_timeout_s <= 0 else args.method_timeout_s
    rs = tuple(args.random_states)
    timeout_note = "off" if method_timeout_s is None else (f"{method_timeout_s / 3600:.1f}h" if method_timeout_s >= 3600 else f"{method_timeout_s:.0f}s")
    print(f"dataset={cfg.name}  data_seed={data_seed}  methods={','.join(methods)}  n_lambda={n_lambda}  reruns={'off' if args.no_rerun else ','.join(map(str, rs))}  method_timeout={timeout_note}", flush=True)

    sess, results = Session(cfg, data_seed, method_timeout_s=method_timeout_s), {}
    for name in methods:
        print(f"=== {name} ===", flush=True)
        sess.begin_method()
        try:
            results[name] = sweep_method(sess, name, n_lambda=n_lambda)
            if not args.no_rerun:
                print(f"--- {name} reruns (random_state in {list(rs)}) ---", flush=True)
                results[name] = rerun_best(sess, name, results[name], rs)
        except MethodSweepTimeoutError as exc:
            print(f"TIMEOUT {name} -> {exc}", flush=True)
            if name in results:
                print(f"  (keeping partial sweep result for {name})", flush=True)
        except Exception as exc:
            print(f"FAIL {name} -> {exc}", flush=True)
    summary = [m for m in (METHOD_NAMES if len(methods) == len(METHOD_NAMES) else methods) if m in results]
    if summary:
        print_results_table(summary, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
