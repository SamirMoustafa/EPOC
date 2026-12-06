#!/usr/bin/env bash
# Appendix ablations (NoRepair) — needs repo .cache; HPs are hardcoded in the script.
# Target: dgx-h100-em2. Prebuild once: bash scripts/slurm_gemm_setup.sh
#
#SBATCH --job-name=epoc-ablation
#SBATCH --partition=p_csunivie
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_ablation_%j.out
#SBATCH --error=logs/slurm_ablation_%j.err

set -euo pipefail

REPO="/srv/home/users/anonymous_user/Projects/minibatch-pdc-dp-means-clone"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy
export UV_NO_SYNC=1
export HF_HOME="${REPO}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS=1

ABLATION_CMD="${ABLATION_CMD:-uv run --no-sync python scripts/compare_speculate_baseline.py --random-states 0 1 2 3 4 5 6 7 8 9 --skip-missing-data}"
LOG_NAME="${LOG_NAME:-ablation/speculate_baseline_all9.txt}"

mkdir -p "${REPO}/logs/ablation" "${UV_CACHE_DIR}" "${HF_DATASETS_CACHE}"
cd "${REPO}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} ==="
date

module load gcc/15.2 2>/dev/null || true
# shellcheck disable=SC1091
source "${REPO}/scripts/slurm_gemm_setup.sh"
slurm_activate_mkl "${REPO}"

echo "=== run: ${ABLATION_CMD} ==="
# shellcheck disable=SC2086
eval ${ABLATION_CMD} | tee "${REPO}/logs/${LOG_NAME}"

echo "=== done ==="
date
