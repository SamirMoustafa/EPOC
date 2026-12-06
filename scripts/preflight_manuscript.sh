#!/usr/bin/env bash
# Preflight checks before a full manuscript experiment rerun.
# Exit 0 only if the suite can start without immediate hard failures.
#
# Usage (on the dual-socket Xeon node / login that mounts the repo):
#   bash scripts/preflight_manuscript.sh
#   bash scripts/preflight_manuscript.sh --require-imagenet

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

REQUIRE_IMAGENET=false
for arg in "$@"; do
  case "$arg" in
    --require-imagenet) REQUIRE_IMAGENET=true ;;
    -h|--help)
      sed -n '1,20p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

_ok() { echo "OK  $*"; }
_warn() { echo "WARN $*"; }
_fail() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
FAILS=0

echo "=== preflight repo=$REPO ==="

command -v uv >/dev/null && _ok "uv=$(command -v uv)" || _fail "uv not on PATH"
command -v python3 >/dev/null && _ok "python3=$(python3 --version 2>&1)" || _fail "python3 missing"

if [ -d .venv ]; then
  _ok ".venv present"
else
  _warn ".venv missing — run: bash scripts/setup_dev.sh"
fi

if compgen -G "parallel_online_minibatch_dp_means/_solver_cpp*.so" >/dev/null; then
  _ok "C++ extension built: $(ls parallel_online_minibatch_dp_means/_solver_cpp*.so | tr '\n' ' ')"
else
  _fail "C++ extension missing — run: bash scripts/setup_dev.sh (or uv pip install --no-build-isolation -e .)"
fi

for ds in imagenet100 imagenet1k; do
  if compgen -G ".cache/${ds}_*.npz" >/dev/null; then
    _ok "$ds feature cache: $(ls .cache/${ds}_*.npz | head -1)"
  else
    if $REQUIRE_IMAGENET; then
      _fail "$ds cache missing — run: uv run python scripts/prepare_imagenet_features.py --dataset $ds --device cuda"
    else
      _warn "$ds cache missing (ImageNet evals will fail until prepared)"
    fi
  fi
done

# Import smoke (does not download data).
if [ -x .venv/bin/python ]; then
  if .venv/bin/python - <<'PY'
import sys
sys.path[:0] = [".", "scripts"]
from best_hyperparams import BEST_HPS, PAPER_DATASETS, online_hps
from compare_speculate_baseline import PAPER_DATASETS as ABLATION_DATASETS
from datasets import list_datasets, get_config
from run_experiments import METHOD_NAMES, CLI_METHODS
assert "online" in METHOD_NAMES and "gemm_epoc" in METHOD_NAMES
assert "epoc" in CLI_METHODS and "speculate_only" in CLI_METHODS
assert set(BEST_HPS) == set(PAPER_DATASETS) == set(ABLATION_DATASETS)
assert all(len(BEST_HPS[ds]) == 11 for ds in PAPER_DATASETS)
lam, batch, maxc = online_hps("mnist")
assert lam > 0 and batch > 0 and maxc > 0
print("imports ok; methods=", len(METHOD_NAMES), "datasets=", len(list_datasets()), "best_hp_datasets=", len(BEST_HPS))
for name in ("gauss_2d", "mnist", "imagenet100", "kddcup99"):
    c = get_config(name)
    assert c.lambda_min > 0 and c.lambda_max > c.lambda_min
# Optuna stays available for rediscovery (sweep_hyperparams.py).
import optuna  # noqa: F401
import cmaes  # noqa: F401
print("optuna/cmaes ok (optional rediscovery)")
PY
  then
    _ok "Python imports / fixed-HP + Optuna wiring"
  else
    _fail "Python import smoke failed"
  fi
else
  _warn "skip import smoke (.venv/bin/python missing)"
fi

# CLI entrypoints exist.
for s in best_hyperparams.py eval_best_hps.py sweep_hyperparams.py benchmark.py compare_speculate_baseline.py strong_scaling.py prepare_imagenet_features.py; do
  if [ -f "scripts/$s" ]; then
    _ok "scripts/$s"
  else
    _fail "missing scripts/$s"
  fi
done

mkdir -p logs/main/datasets logs/main/runtime logs/ablation
_ok "log dirs ready"

echo ""
if [ "$FAILS" -eq 0 ]; then
  echo "PREFLIGHT PASSED"
  exit 0
fi
echo "PREFLIGHT FAILED ($FAILS issue(s))"
exit 1
