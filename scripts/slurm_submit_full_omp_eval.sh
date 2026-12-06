#!/usr/bin/env bash
# Submit OMP=16 best-HP eval on dgx-h100-em2.
#
#   bash scripts/slurm_gemm_setup.sh                 # once
#   bash scripts/slurm_submit_full_omp_eval.sh
#
# Optional: SKIP_MKL_SETUP=1
# Logs: logs/main/datasets_full_omp/<dataset>.txt

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

mkdir -p logs/main/datasets_full_omp logs/slurm

if [ "${SKIP_MKL_SETUP:-0}" != "1" ]; then
  echo "=== ensuring shared MKL .venv (once) ==="
  bash scripts/slurm_gemm_setup.sh
fi

JOB=$(sbatch --parsable scripts/slurm_eval_full_omp.sbatch)
echo "OMP=16 best-HP array job: ${JOB}"
cat <<EOF

Submitted (dgx-h100-em2):
  Array job : ${JOB}
  Resources : 16 CPUs/task, 64 GB, 24h
  OpenMP    : OMP_NUM_THREADS=16, OMP_PLACES=cores, OMP_PROC_BIND=close
  BLAS      : MKL/OPENBLAS_NUM_THREADS=1
  Methods   : all README best-HP methods + epoc
  Seeds     : 0..9
  Logs      : logs/main/datasets_full_omp/<dataset>.txt
  Slurm out : logs/slurm_fullomp_${JOB}_*.out

Monitor:
  squeue -u \$USER
  tail -f logs/main/datasets_full_omp/*.txt
EOF
