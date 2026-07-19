#!/bin/bash
# Slurm launcher for hyperparameter sweeps (scripts/run_pipeline.sh).
#
# One array task per dataset — each gets its own 36h wall clock.
# 16 CPUs: matches OMP_NUM_THREADS=16; DACE uses ≤4 processes; OpenBLAS=1.
# With 16 CPUs × 9 tasks = 144 < 224 on dgx-h100-em2, so all can run together.
# ImageNet feature caches must already exist (.cache/imagenet*.npz); we pass
# --no-imagenet so no GPU is required. --keep-cache avoids parallel jobs deleting
# each other's shared-prefix caches (gmm_*/tabular_*).
#
# Usage:
#   sbatch scripts/slurm_pipeline.sbatch
#   N_TRIALS=16 sbatch --export=ALL,N_TRIALS=16 scripts/slurm_pipeline.sbatch
#
#SBATCH --job-name=epoc-sweep
#SBATCH --partition=p_csunivie
#SBATCH --nodelist=dgx-h100-em2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/slurm_pipeline_%A_%a.out
#SBATCH --error=logs/slurm_pipeline_%A_%a.err

set -euo pipefail

# Must match datasets.py / run_pipeline.sh ALL_DATASETS (all 9).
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

REPO="/srv/home/users/samirm97cs/Projects/minibatch-pdc-dp-means"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy
export HF_HOME="${REPO}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

# OpenMP for C++/DACE; keep OpenBLAS single-threaded to avoid nested-OMP
# "Detect OpenMP Loop" spam / possible hangs.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS=1

N_TRIALS="${N_TRIALS:-12}"
DS="${DATASETS[${SLURM_ARRAY_TASK_ID}]}"

mkdir -p "${REPO}/logs" "${UV_CACHE_DIR}" "${HF_DATASETS_CACHE}"
cd "${REPO}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} array=${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} cpus=${SLURM_CPUS_PER_TASK} ==="
echo "=== dataset=${DS}  N_TRIALS=${N_TRIALS}  OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}  OMP_NUM_THREADS=${OMP_NUM_THREADS} ==="
date
lscpu | grep -E 'Model name|CPU\(s\)|Thread|Core|Socket' || true

module load gcc/15.2 2>/dev/null || true
module load openblas/0.3.28

# Refuse to start ImageNet without a feature cache (no GPU in this job).
case "$DS" in
    imagenet100|imagenet1k)
        if [ -z "$(ls "${REPO}/.cache/${DS}_"*.npz 2>/dev/null)" ]; then
            echo "ERROR: ${DS} feature cache missing under .cache/ — run prepare_imagenet_features.py first"
            exit 1
        fi
        ;;
esac

echo "=== run_pipeline --no-imagenet --keep-cache --only ${DS} ==="
N_TRIALS="${N_TRIALS}" bash scripts/run_pipeline.sh --no-imagenet --keep-cache --only "${DS}"

echo "=== done ${DS} ==="
date
