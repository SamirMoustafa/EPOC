#!/bin/bash
# Canonical Slurm launcher for this project — pinned to dgx-h100-em2 (OpenBLAS).
#
# Keeps a persistent node-local tree under /tmp (same host every job) so we
# skip the ~3–4 min uv sync + extension rebuild when nothing changed.
# Force a clean rebuild with:  sbatch --export=ALL,FORCE_REBUILD=1,...
#
# Usage:
#   sbatch scripts/slurm_bench.sbatch
#   sbatch --export=ALL,BENCH_CMD='uv run python benchmark.py --n 100000 --repeats 50',LOG_NAME=runtime_N1e5_r50.txt \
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

REPO="/srv/home/users/samirm97cs/Projects/minibatch-pdc-dp-means"
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${REPO}/.cache/uv"
export UV_LINK_MODE=copy

BENCH_CMD="${BENCH_CMD:-uv run python benchmark.py --n 10000 --repeats 50}"
LOG_NAME="${LOG_NAME:-runtime_bench_dgx_h100_em2.txt}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"

mkdir -p "${REPO}/logs" "${UV_CACHE_DIR}"

# Persistent per-node workdir (not per-job) — local SSD, reused across jobs.
WORKDIR="/tmp/${USER}/epoc_bench_${SLURMD_NODENAME}"
mkdir -p "${WORKDIR}"

echo "=== host=$(hostname) job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK} ==="
date
lscpu | grep -E 'Model name|CPU\(s\)|Thread|Core|Socket|MHz' || true

module load gcc/15.2 2>/dev/null || true
module load openblas/0.3.28

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores

echo "=== syncing project to ${WORKDIR} (persistent) ==="
rsync -a \
  --exclude '.venv' --exclude '.cache' --exclude 'logs' \
  --exclude '.ruff_cache' --exclude '.hf-cache' --exclude '__pycache__' \
  --exclude '*.egg-info' --exclude 'build' --exclude '.git' \
  --exclude '*.so' --exclude '*.so.*' \
  "${REPO}/" "${WORKDIR}/"
cd "${WORKDIR}"

_so_glob=(parallel_online_minibatch_dp_means/_solver_cpp*.so)
_need_rebuild=0
if [[ "${FORCE_REBUILD}" == "1" ]]; then
  echo "=== FORCE_REBUILD=1 ==="
  _need_rebuild=1
elif [[ ! -d .venv ]]; then
  echo "=== no .venv in workdir ==="
  _need_rebuild=1
elif ! compgen -G "parallel_online_minibatch_dp_means/_solver_cpp*.so" > /dev/null; then
  echo "=== extension .so missing ==="
  _need_rebuild=1
elif ! ldd "${_so_glob[0]}" 2>/dev/null | grep -qi openblas; then
  echo "=== extension not linked to OpenBLAS ==="
  _need_rebuild=1
else
  # Rebuild if any C++/setup source is newer than the extension.
  if find setup.py parallel_online_minibatch_dp_means \
      \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.py' -o -name 'setup.py' \) \
      -newer "${_so_glob[0]}" -print -quit | grep -q .; then
    echo "=== sources newer than extension ==="
    _need_rebuild=1
  fi
fi

if [[ "${_need_rebuild}" == "1" ]]; then
  echo "=== uv sync + rebuild (OpenBLAS) ==="
  uv venv --python 3.12 --allow-existing
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv sync --no-dev
  # Re-link against loaded OpenBLAS (needs pybind11 in-env for --no-build-isolation).
  uv pip install "pybind11>=2.11"
  uv pip install --no-build-isolation --force-reinstall --no-deps -e .
  echo "--- build/setup.log ---"
  cat build/setup.log || true
  echo "--- linked libs ---"
  ldd parallel_online_minibatch_dp_means/_solver_cpp*.so | grep -iE 'mkl|openblas|blas|omp' || true
else
  echo "=== reuse existing env + extension (skip rebuild) ==="
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo "--- linked libs ---"
  ldd parallel_online_minibatch_dp_means/_solver_cpp*.so | grep -iE 'mkl|openblas|blas|omp' || true
fi

echo "=== run: ${BENCH_CMD} ==="
# shellcheck disable=SC2086
eval ${BENCH_CMD} | tee "${REPO}/logs/${LOG_NAME}"

echo "=== done ==="
date
