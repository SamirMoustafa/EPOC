# Proof scripts

Executable checks for the formal results in


## Run all

```bash
uv run python proofs/run_all.py
```

Non-zero exit if any script fails.

## Script manuscript map

| Script | Manuscript name |
| --- | --- |
| [`lem_order.py`](lem_order.py) | Lemma (Order-invariance of updates) |
| [`lem_prefix_exact.py`](lem_prefix_exact.py) | Lemma (Prefix exactness) |
| [`lem_progress.py`](lem_progress.py) | Lemma (Strict progress) |
| [`thm_endtoend.py`](thm_endtoend.py) | Theorem (End-to-end equivalence) |
| [`prop_bitexact.py`](prop_bitexact.py) | Proposition (Bit-exact reproduction under a fixed configuration) |
| [`lem_drift.py`](lem_drift.py) | Lemma (Harmonic drift bound) |
| [`prop_margin.py`](prop_margin.py) | Proposition (Drift-margin label stability) |
| [`prop_apriori.py`](prop_apriori.py) | Proposition (A priori drift bound) |
| [`cor_pruning.py`](cor_pruning.py) | Corollary (Certified-point pruning) |
| [`lem_nearest_stability.py`](lem_nearest_stability.py) | Lemma (Nearest-distance stability) |
| [`lem_gemm.py`](lem_gemm.py) | Lemma (GEMM distance rounding) |
| [`cor_gemm_creation.py`](cor_gemm_creation.py) | Corollary (Drift bound and creation pruning under GEMM …) |
| [`run_all.py`](run_all.py) | Driver: runs every script above in appendix order |

