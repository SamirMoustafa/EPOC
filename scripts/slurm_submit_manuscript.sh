#!/usr/bin/env bash
# Submit manuscript suite on dgx-h100-em2 (Xeon 8480C) with a shared uv-MKL .venv.
#
#   bash scripts/slurm_gemm_setup.sh          # once
#   bash scripts/preflight_manuscript.sh --require-imagenet
#   bash scripts/slurm_submit_manuscript.sh
#
# Default Q1 path: fixed best HPs (eval_best_hps.py).
# Optuna rediscovery: USE_SWEEP=1 bash scripts/slurm_submit_manuscript.sh
#
# Optional: SKIP_PREFLIGHT=1  SKIP_MKL_SETUP=1
#           USE_SWEEP=1 N_TRIALS=100 STAGE_TIMEOUT_HOURS=1.5 N_JOBS=10

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export HF_HOME="${HF_HOME:-$REPO/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export USE_SWEEP="${USE_SWEEP:-0}"

mkdir -p logs/main/datasets logs/main/runtime logs/ablation logs/slurm

# Build MKL + pdc-dp-means .venv once (shared NFS); jobs only activate.
if [ "${SKIP_MKL_SETUP:-0}" != "1" ]; then
  echo "=== ensuring shared MKL .venv (once) ==="
  bash scripts/slurm_gemm_setup.sh
fi

if [ "${SKIP_PREFLIGHT:-0}" != "1" ]; then
  bash scripts/preflight_manuscript.sh --require-imagenet
fi

if [ "$USE_SWEEP" = "1" ]; then
  echo "=== submitting Optuna sweeps on dgx-h100-em2 ==="
else
  echo "=== submitting fixed-HP eval on dgx-h100-em2 ==="
fi

Q1_JOB=$(sbatch --parsable \
  --export=ALL,USE_SWEEP="${USE_SWEEP}",N_TRIALS="${N_TRIALS:-100}",STAGE_TIMEOUT_HOURS="${STAGE_TIMEOUT_HOURS:-3}",N_JOBS="${N_JOBS:-10}" \
  scripts/slurm_pipeline.sbatch)
echo "Q1 dataset array job: ${Q1_JOB}"

submit_bench() {
  local n="$1" log="$2" time_lim="$3"
  sbatch --parsable \
    --job-name="epoc-rt-N${n}" \
    --time="${time_lim}" \
    --export=ALL,BENCH_CMD="uv run --no-sync python scripts/benchmark.py --n ${n} --repeats 50 --d 2 16 64 256 1024 2048",LOG_NAME="main/runtime/${log}" \
    scripts/slurm_bench.sbatch
}

RT4=$(submit_bench 10000 N1e4_r50.txt 02:00:00)
RT5=$(submit_bench 100000 N1e5_r50.txt 04:00:00)
RT6=$(submit_bench 1000000 N1e6_r50.txt 08:00:00)
echo "Q2/Q3 runtime jobs: ${RT4} ${RT5} ${RT6}"

SCALE_JOB=$(sbatch --parsable \
  --job-name=epoc-scale \
  --time=04:00:00 \
  --export=ALL,BENCH_CMD="uv run --no-sync python scripts/strong_scaling.py --n 1000000 --d 256 --repeats 5 --threads 1 2 4 8 10",LOG_NAME="ablation/strong_scaling_N1e6_d256.txt" \
  scripts/slurm_bench.sbatch)
echo "Appendix strong-scaling job: ${SCALE_JOB}"

NOREPAIR_JOB=$(sbatch --parsable \
  --export=ALL,ABLATION_CMD="uv run --no-sync python scripts/compare_speculate_baseline.py --random-states 0 1 2 3 4 5 6 7 8 9 --skip-missing-data",LOG_NAME="ablation/speculate_baseline_all9.txt" \
  scripts/slurm_ablation.sbatch)
echo "Appendix NoRepair job (hardcoded Online HPs): ${NOREPAIR_JOB}"

cat <<EOF

Submitted (dgx-h100-em2):
  Q1 datasets (array)   : ${Q1_JOB}   → logs/main/datasets/<ds>.txt  (USE_SWEEP=${USE_SWEEP})
  Runtime N=1e4         : ${RT4}      → logs/main/runtime/N1e4_r50.txt
  Runtime N=1e5         : ${RT5}      → logs/main/runtime/N1e5_r50.txt
  Runtime N=1e6         : ${RT6}      → logs/main/runtime/N1e6_r50.txt
  Strong scaling        : ${SCALE_JOB}→ logs/ablation/strong_scaling_N1e6_d256.txt
  NoRepair              : ${NOREPAIR_JOB} → logs/ablation/speculate_baseline_all9.txt

Monitor:
  squeue -u \$USER
  tail -f logs/main/datasets/*.txt
EOF
