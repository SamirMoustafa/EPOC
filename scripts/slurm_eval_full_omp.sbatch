#!/bin/bash
# OpenMP=16 best-HP eval — one array task per dataset on dgx-h100-em2.
#
# OMP=16 matches the manuscript quality/ablation thread cap and allows several
# datasets to run concurrently (vs one-socket 56). Physical-core placement:
# OMP_PLACES=cores + PROC_BIND=close. BLAS stays single-threaded.
#
# README / best_hyperparams.py knobs, 10 test seeds, all methods + epoc.
# Logs: logs/main/datasets_full_omp/ (does NOT overwrite OMP=1 quality logs).
#
# Prebuild once: bash scripts/slurm_gemm_setup.sh
# Submit:       bash scripts/slurm_submit_full_omp_eval.sh
#
#SBATCH --job-name=epoc-omp16
#SBATCH --partition=p_csunivie
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/slurm_fullomp_%A_%a.out
#SBATCH --error=logs/slurm_fullomp_%A_%a.err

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

REPO="/srv/home/users/anonymous_user/Projects/minibatch-pdc-dp-means"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy
export UV_NO_SYNC=1
export HF_HOME="${REPO}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

DS="${DATASETS[${SLURM_ARRAY_TASK_ID}]}"
LOG_DIR="${REPO}/logs/main/datasets_full_omp"
LOG="${LOG_DIR}/${DS}.txt"

mkdir -p "${LOG_DIR}" "${REPO}/logs" "${UV_CACHE_DIR}" "${HF_DATASETS_CACHE}"
cd "${REPO}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} array=${SLURM_ARRAY_TASK_ID} ds=${DS} cpus=${SLURM_CPUS_PER_TASK} ==="
date
lscpu | grep -E 'Model name|CPU\(s\)|Socket|NUMA|Thread|Core' || true
echo "OMP_NUM_THREADS=${OMP_NUM_THREADS} OMP_PLACES=${OMP_PLACES} OMP_PROC_BIND=${OMP_PROC_BIND}"
echo "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS} MKL_NUM_THREADS=${MKL_NUM_THREADS}"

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

echo "=== eval_best_hps (all methods + epoc, 10 seeds) -> ${LOG} ==="
stdbuf -oL -eL uv run --no-sync python scripts/eval_best_hps.py \
    --dataset "${DS}" \
    --random-states 0 1 2 3 4 5 6 7 8 9 \
    | tee "${LOG}"

echo "=== done ${DS} ==="
date
