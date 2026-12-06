#!/bin/bash
# Q1 fixed-HP dataset eval — one array task per dataset.
# Target: dgx-h100-em2. Requires a prebuilt MKL .venv (once):
#   bash scripts/slurm_gemm_setup.sh
# Jobs only activate — no rebuild.
#
# Default: scripts/eval_best_hps.py (README best HPs).
# Optuna discovery: USE_SWEEP=1 sbatch --export=ALL,USE_SWEEP,N_TRIALS,... \
#   scripts/slurm_pipeline.sbatch
#
# Usage:
#   sbatch scripts/slurm_pipeline.sbatch
#
#SBATCH --job-name=epoc-eval
#SBATCH --partition=p_csunivie
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00

#SBATCH --array=0-8
#SBATCH --output=logs/slurm_pipeline_%A_%a.out
#SBATCH --error=logs/slurm_pipeline_%A_%a.err

set -euo pipefail

DATASETS=(
    gauss_2d
    gauss_10d
    mnist
    fashion_mnist
    infmnist
    imagenet100
    imagenet1k
    covertype
    kddcup99
)

REPO="/srv/home/users/anonymous_user/Projects/minibatch-pdc-dp-means-clone"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy
export HF_HOME="${REPO}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export UV_NO_SYNC=1

USE_SWEEP="${USE_SWEEP:-0}"
DS="${DATASETS[${SLURM_ARRAY_TASK_ID}]}"

mkdir -p "${REPO}/logs" "${UV_CACHE_DIR}" "${HF_DATASETS_CACHE}"
cd "${REPO}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} array=${SLURM_ARRAY_TASK_ID} ds=${DS} use_sweep=${USE_SWEEP} ==="
date
lscpu | grep -E 'Model name|CPU\(s\)|Socket' || true

module load gcc/15.2 2>/dev/null || true
# shellcheck disable=SC1091
source "${REPO}/scripts/slurm_gemm_setup.sh"
slurm_activate_mkl "${REPO}"

case "$DS" in
    imagenet100|imagenet1k)
        if [ -z "$(ls "${REPO}/.cache/${DS}_"*.npz 2>/dev/null)" ]; then
            echo "ERROR: ${DS} feature cache missing under .cache/"
            exit 1
        fi
        ;;
esac

echo "=== run_pipeline --only ${DS} ==="
USE_SWEEP="${USE_SWEEP}" \
N_TRIALS="${N_TRIALS:-100}" \
STAGE_TIMEOUT_HOURS="${STAGE_TIMEOUT_HOURS:-3}" \
METHOD_TIMEOUT_HOURS="${METHOD_TIMEOUT_HOURS:-10}" \
N_JOBS="${N_JOBS:-10}" \
  bash scripts/run_pipeline.sh --no-imagenet --keep-cache --only "${DS}"

echo "=== done ${DS} ==="
date
