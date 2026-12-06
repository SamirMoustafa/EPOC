# Proof scripts

Executable checks for the formal results in "EPOC: Exact Parallel Online Clustering"
(KDD 2027, https://doi.org/10.1145/3862868.3871120). Each script checks one result
numerically; the proofs themselves are in Appendix A of the paper.

## Run all

```bash
uv run python proofs/run_all.py
```

Non-zero exit if any script fails.

## Script manuscript map

| Script | Result in the paper | Proof |
| --- | --- | --- |
| [`lem_order.py`](lem_order.py) | Lemma 4.2 (Order-invariance of updates) | Appendix A.1 |
| [`lem_prefix_exact.py`](lem_prefix_exact.py) | Lemma 4.5 (Prefix exactness) | Appendix A.2 |
| [`lem_progress.py`](lem_progress.py) | Lemma 4.6 (Strict progress) | Appendix A.3 |
| [`thm_endtoend.py`](thm_endtoend.py) | Theorem 4.8 (End-to-end equivalence) | Appendix A.4 |
| [`prop_bitexact.py`](prop_bitexact.py) | Proposition 4.9 (Bit-exact reproduction under a fixed configuration) | Appendix A.5 |
| [`lem_drift.py`](lem_drift.py) | Lemma 4.10 (Harmonic drift bound) | Appendix A.6 |
| [`prop_margin.py`](prop_margin.py) | Proposition 4.11 (Drift-margin label stability) | Appendix A.7 |
| [`prop_apriori.py`](prop_apriori.py) | Proposition 4.12 (A priori drift bound) | Appendix A.8 |
| [`cor_pruning.py`](cor_pruning.py) | Corollary 4.13 (Certified-point pruning) | Appendix A.9 |
| [`lem_nearest_stability.py`](lem_nearest_stability.py) | Lemma 4.14 (Nearest-distance stability) | Appendix A.10 |
| [`lem_gemm.py`](lem_gemm.py) | Lemma 4.16 (GEMM distance rounding) | Appendix A.11 |
| [`cor_gemm_creation.py`](cor_gemm_creation.py) | Corollary 4.18 (Drift bound and creation pruning under GEMM rounding) | Appendix A.12 |
| [`run_all.py`](run_all.py) | Runs every script above in appendix order | |

