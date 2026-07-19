"""Run every proof script in this directory and report pass/fail.

Usage:  python3 proofs/run_all.py
Exit code is non-zero if any script fails.

Scripts mirror the appendix proofs in docs/manuscript/9.appendix.tex
(labels with Appendix~\\ref{app:proof-*}).  Results whose proofs are
immediate in 5.methodology.tex (cor:reduction, cor:prefix, thm:batch,
cor:creation-pruning, cor:gemm-cert) have no scripts here.
"""

import importlib.util
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent

# Order follows the appendix proof sections in 9.appendix.tex.
SCRIPTS = [
    "lem_order.py",
    "lem_prefix_exact.py",
    "lem_progress.py",
    "thm_endtoend.py",
    "prop_bitexact.py",
    "lem_drift.py",
    "prop_margin.py",
    "prop_apriori.py",
    "cor_pruning.py",
    "lem_nearest_stability.py",
    "lem_gemm.py",
    "cor_gemm_creation.py",
]


def run_one(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def main():
    failures = []
    for name in SCRIPTS:
        path = HERE / name
        if not path.exists():
            print(f"MISSING  {name}")
            failures.append(name)
            continue
        try:
            run_one(path)
        except Exception:
            print(f"FAIL  {name}")
            traceback.print_exc()
            failures.append(name)
    print("-" * 60)
    if failures:
        print(f"{len(failures)} FAILED: {', '.join(failures)}")
        sys.exit(1)
    print(f"ALL {len(SCRIPTS)} PROOF SCRIPTS PASSED")


if __name__ == "__main__":
    main()
