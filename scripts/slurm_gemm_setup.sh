#!/usr/bin/env bash
# One-shot MKL (+ pdc-dp-means) build for the cluster shared .venv.
# Works on shelob / dgx-h100-em2 (no reliance on system OpenBLAS modules).
#
# Run ONCE before submitting jobs (login node or any compute node with NFS):
#   bash scripts/slurm_gemm_setup.sh
#
# Slurm jobs must NOT rebuild — they only activate the existing .venv:
#   source scripts/slurm_gemm_setup.sh && slurm_activate_mkl "${REPO}"

_slurm_repo_root() {
  cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd
}

# Extension built for this venv's Python (ignore stray darwin / other-tag .so files).
_slurm_solver_so() {
  local root="$1"
  local py ext so
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    py="${VIRTUAL_ENV}/bin/python"
  elif command -v python >/dev/null 2>&1; then
    py=python
  else
    py=python3
  fi
  ext="$("${py}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or "")')"
  if [[ -z "${ext}" ]]; then
    echo "ERROR: could not resolve EXT_SUFFIX for $(${py} -V 2>&1)" >&2
    return 1
  fi
  so="${root}/parallel_online_minibatch_dp_means/_solver_cpp${ext}"
  if [[ ! -f "${so}" ]]; then
    echo "ERROR: expected extension missing: ${so}" >&2
    echo "  (other .so present may be from another OS/Python — ignored)" >&2
    return 1
  fi
  echo "${so}"
}

# Activate existing MKL env. Fail fast if missing / not MKL-linked / pdc missing.
slurm_activate_mkl() {
  local root venv so
  root="${1:-}"
  if [[ -z "${root}" ]]; then
    root="$(_slurm_repo_root)"
  fi
  venv="${root}/.venv"
  if [[ ! -x "${venv}/bin/python" ]]; then
    echo "ERROR: ${venv} missing — run: bash scripts/slurm_gemm_setup.sh" >&2
    return 1
  fi
  # shellcheck disable=SC1091
  source "${venv}/bin/activate"
  export UV_PROJECT_ENVIRONMENT="${venv}"
  export UV_NO_SYNC=1
  export LD_LIBRARY_PATH="${venv}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

  so="$(_slurm_solver_so "${root}")" || return 1
  if ! ldd "${so}" 2>/dev/null | grep -qi mkl; then
    echo "ERROR: $(basename "${so}") not linked to MKL — run: bash scripts/slurm_gemm_setup.sh" >&2
    ldd "${so}" 2>/dev/null | grep -iE 'mkl|blas|not found' || true
    return 1
  fi
  if ! python -c 'import pdc_dp_means' 2>/dev/null; then
    echo "ERROR: pdc_dp_means not importable — run: bash scripts/slurm_gemm_setup.sh" >&2
    return 1
  fi
  echo "=== MKL env ready (${venv}; $(basename "${so}"); pdc_dp_means OK) ==="
}

# Compat alias: old sbatch called _slurm_gemm_setup (rebuild). New policy = activate only.
_slurm_gemm_setup() {
  slurm_activate_mkl "$@"
}

# Build/install MKL + pdc-dp-means + editable package into .venv (once).
slurm_build_mkl() {
  local root venv so
  root="$(_slurm_repo_root)"
  cd "${root}"
  venv="${root}/.venv"
  export PATH="${HOME}/.local/bin:${PATH}"
  export UV_CACHE_DIR="${root}/.cache/uv"
  export UV_LINK_MODE=copy
  mkdir -p "${UV_CACHE_DIR}"

  if [[ -d "${venv}" && ! -x "${venv}/bin/python" ]]; then
    rm -rf "${venv}"
  fi

  echo "=== submodules (pdc-dp-means) ==="
  if [[ -d "${root}/.git" ]] || [[ -f "${root}/.git" ]]; then
    git submodule update --init --recursive
  elif [[ -d "${root}/dependencies/pdc-dp-means" ]]; then
    echo "=== no .git — using existing dependencies/pdc-dp-means ==="
  else
    echo "ERROR: dependencies/pdc-dp-means missing and no git checkout" >&2
    return 1
  fi

  uv venv --python 3.12 --allow-existing "${venv}"
  export UV_PROJECT_ENVIRONMENT="${venv}"
  # shellcheck disable=SC1091
  source "${venv}/bin/activate"
  export LD_LIBRARY_PATH="${venv}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export PKG_CONFIG_PATH="${venv}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"

  echo "=== project + sweep deps (uv sync) ==="
  # The dev group includes the Optuna/CMA-ES sweep runtime.
  uv sync --active

  echo "=== build deps + MKL + sklearn (for pdc Cython) ==="
  # Match setup_dev pins: pdc-dp-means needs sklearn .pxd + numpy<2.
  uv pip install \
    setuptools wheel \
    "Cython>=0.29,<3" \
    "numpy>=1.26,<2" \
    "scikit-learn>=1.2,<1.3" \
    "pybind11>=2.11" \
    mkl mkl-devel mkl-include
  export PKG_CONFIG_PATH="${venv}/lib/pkgconfig"
  if ! pkg-config --exists mkl-dynamic-lp64-seq; then
    echo "ERROR: mkl-dynamic-lp64-seq.pc not found" >&2
    return 1
  fi

  echo "=== install pdc-dp-means (submodule) ==="
  uv pip install --no-build-isolation -e dependencies/pdc-dp-means

  echo "=== rebuild extension against MKL ==="
  uv pip install --no-build-isolation --force-reinstall --no-deps -e .
  cat build/setup.log 2>/dev/null || true

  so="$(_slurm_solver_so "${root}")" || return 1
  echo "--- linked libs ($(basename "${so}")) ---"
  ldd "${so}" | grep -iE 'mkl|openblas|blas|not found' || true
  if ! grep -qi 'mkl via pkg-config' build/setup.log 2>/dev/null; then
    echo "ERROR: setup.py did not enable MKL" >&2
    return 1
  fi
  if ! ldd "${so}" | grep -qi mkl; then
    echo "ERROR: extension did not link against MKL" >&2
    return 1
  fi

  echo "=== import smoke ==="
  python - <<'PY'
import cmaes  # noqa: F401
import numpy as np
import optuna  # noqa: F401
import pdc_dp_means  # noqa: F401
from pdc_dp_means import MiniBatchDPMeans
from parallel_online_minibatch_dp_means import MiniBatchPDCDPMeans

X = np.random.randn(64, 8)
MiniBatchDPMeans(n_clusters=1, delta=1.0, batch_size=32, random_state=0).partial_fit(X)
MiniBatchPDCDPMeans(lambda_=2.0, maximum_centroids=8, variant="gemm_epoc").partial_fit(X)
print("smoke OK: pdc_dp_means + gemm_epoc + optuna")
PY
  echo "=== MKL build done ==="
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  set -euo pipefail
  slurm_build_mkl
  slurm_activate_mkl
fi
