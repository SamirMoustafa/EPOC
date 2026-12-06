#!/bin/bash
# Runtime / scaling benches on dgx-h100-em2. Shared MKL .venv (no rebuild).
# Prebuild once: bash scripts/slurm_gemm_setup.sh
#
# Usage:
#   sbatch scripts/slurm_bench.sbatch
#   sbatch --export=ALL,BENCH_CMD='uv run --no-sync python scripts/benchmark.py --n 100000 --repeats 50',LOG_NAME=main/runtime/N1e5_r50.txt \
#     scripts/slurm_bench.sbatch
#
#SBATCH --job-name=epoc-bench
#SBATCH --partition=p_csunivie
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --cpus-per-task=112
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_bench_%j.out
#SBATCH --error=logs/slurm_bench_%j.err

set -euo pipefail

REPO="/srv/home/users/anonymous_user/Projects/minibatch-pdc-dp-means-clone"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy
export UV_NO_SYNC=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores

BENCH_CMD="${BENCH_CMD:-uv run --no-sync python scripts/benchmark.py --n 10000 --repeats 50}"
LOG_NAME="${LOG_NAME:-main/runtime/runtime_bench_em2.txt}"

mkdir -p "${REPO}/logs/$(dirname "${LOG_NAME}")" "${UV_CACHE_DIR}"
cd "${REPO}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK} ==="
date
lscpu | grep -E 'Model name|CPU\(s\)|Socket' || true

module load gcc/15.2 2>/dev/null || true
# shellcheck disable=SC1091
source "${REPO}/scripts/slurm_gemm_setup.sh"
slurm_activate_mkl "${REPO}"

echo "=== run: ${BENCH_CMD} ==="
# shellcheck disable=SC2086
eval ${BENCH_CMD} | tee "${REPO}/logs/${LOG_NAME}"

echo "=== done ==="
date
