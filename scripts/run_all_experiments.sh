#!/usr/bin/env bash
# Run manuscript experiments (main results + ablations) from a fresh clone.
#
# Layout written under logs/:
#   logs/main/datasets/<dataset>.txt   Q1 fixed-HP eval (or Optuna if USE_SWEEP=1)
#   logs/main/runtime/N1e{4,5,6}_r50.txt   Q2/Q3 synthetic runtime + exactness
#   logs/ablation/speculate_baseline_all9.txt   NoRepair ablation
#   logs/ablation/strong_scaling_N1e6_d256.txt  OpenMP strong scaling
#
# Usage:
#   bash scripts/setup_dev.sh                 # once per machine
#   bash scripts/run_all_experiments.sh --smoke
#   bash scripts/run_all_experiments.sh --main
#   bash scripts/run_all_experiments.sh --ablation
#   bash scripts/run_all_experiments.sh --all
#   bash scripts/run_all_experiments.sh --all --no-imagenet
#   bash scripts/run_all_experiments.sh --main --only mnist,gauss_2d
#   USE_SWEEP=1 bash scripts/run_all_experiments.sh --main --only mnist
#
# Smoke mode uses tiny repeats/subsets so another machine can verify the
# pipeline wiring without waiting for full paper runs.

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

export HF_HOME="${HF_HOME:-$REPO/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Unbuffered Python output, so logs fill while a run is in progress.
export PYTHONUNBUFFERED=1
# Paper settings: quality runs and the NoRepair ablation use min(ncpu, 16) OpenMP
# threads; runtime benchmarks below override this with all logical CPUs.
_NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 16)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( _NCPU < 16 ? _NCPU : 16 ))}"

MAIN_DS_DIR="$REPO/logs/main/datasets"
MAIN_RT_DIR="$REPO/logs/main/runtime"
ABL_DIR="$REPO/logs/ablation"
mkdir -p "$MAIN_DS_DIR" "$MAIN_RT_DIR" "$ABL_DIR" "$HF_DATASETS_CACHE"

_ts() { date "+%Y-%m-%d %H:%M:%S"; }
_log() { echo "[$(_ts)] $*"; }

MODE=""
SMOKE=false
SKIP_IMAGENET=false
ONLY=""
KEEP_CACHE=false

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) MODE="smoke"; SMOKE=true ;;
    --main) MODE="main" ;;
    --ablation) MODE="ablation" ;;
    --all) MODE="all" ;;
    --no-imagenet) SKIP_IMAGENET=true ;;
    --keep-cache) KEEP_CACHE=true ;;
    --only=*) ONLY="${1#--only=}" ;;
    --only) shift; ONLY="$1" ;;
    -h|--help)
      sed -n '1,40p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

if [ -z "$MODE" ]; then
  echo "Pick one of: --smoke | --main | --ablation | --all" >&2
  exit 2
fi

PAPER_DATASETS=(gauss_2d gauss_10d mnist fashion_mnist infmnist imagenet100 imagenet1k covertype kddcup99)

_should_run_ds() {
  local ds="$1"
  if [ -z "$ONLY" ]; then return 0; fi
  [[ ",$ONLY," == *",$ds,"* ]]
}

run_main_datasets() {
  _log "MAIN: dataset eval (fixed best HPs) → $MAIN_DS_DIR"
  local rs=(0 1 2 3 4 5 6 7 8 9)
  if $SMOKE; then
    rs=(0 1)
  fi

  if ! $SKIP_IMAGENET && ! $SMOKE; then
    for ds in imagenet100 imagenet1k; do
      _should_run_ds "$ds" || continue
      if [ -z "$(ls "$REPO/.cache/${ds}_"*.npz 2>/dev/null)" ]; then
        _log "PREP $ds features"
        uv run python scripts/prepare_imagenet_features.py --dataset "$ds" --device "${IMAGENET_DEVICE:-cuda}" \
          >"$REPO/logs/main/prepare_${ds}.txt" 2>&1 || _log "WARN prep failed for $ds"
      fi
    done
  fi

  for ds in "${PAPER_DATASETS[@]}"; do
    _should_run_ds "$ds" || continue
    if $SMOKE && [[ "$ds" == imagenet* || "$ds" == infmnist ]]; then
      _log "SMOKE skip heavy dataset $ds"
      continue
    fi
    local out="$MAIN_DS_DIR/${ds}.txt"
    _log "EVAL $ds → $out"
    if ! $KEEP_CACHE; then
      case "$ds" in
        gauss_2d|gauss_10d) rm -f "$REPO/.cache"/gmm_*.npz ;;
        mnist) rm -f "$REPO/.cache"/mnist_pca_*.npz ;;
        fashion_mnist) rm -f "$REPO/.cache"/openml_pca_*.npz ;;
        infmnist) rm -f "$REPO/.cache"/mnist8m_*.npz ;;
        covertype|kddcup99) rm -f "$REPO/.cache"/tabular_*.npz ;;
      esac
    fi
    if [ "${USE_SWEEP:-0}" = "1" ]; then
      local stage_trial_cap="${STAGE_TRIAL_CAP:-100}"
      local stage_timeout_hours="${STAGE_TIMEOUT_HOURS:-3}"
      local method_timeout_hours="${METHOD_TIMEOUT_HOURS:-10}"
      local n_jobs="${N_JOBS:-10}"
      if $SMOKE; then stage_trial_cap=4; n_jobs=2; fi
      uv run python scripts/sweep_hyperparams.py \
        --dataset "$ds" \
        --stage-trial-cap "$stage_trial_cap" \
        --stage-timeout-hours "$stage_timeout_hours" \
        --method-timeout-hours "$method_timeout_hours" \
        --n-jobs "$n_jobs" \
        --random-states "${rs[@]}" \
        >"$out" 2>&1 || _log "FAIL $ds (see $out)"
    else
      local method_args=()
      if $SMOKE; then method_args=(--methods online gemm_epoc kmeans); fi
      uv run python scripts/eval_best_hps.py \
        --dataset "$ds" \
        --random-states "${rs[@]}" \
        "${method_args[@]}" \
        >"$out" 2>&1 || _log "FAIL $ds (see $out)"
    fi
  done
}

run_main_runtime() {
  _log "MAIN: synthetic runtime / exactness → $MAIN_RT_DIR"
  local repeats=50
  # Manuscript: runtime benches use all logical CPUs; quality sweeps stay at OMP≤16.
  local omp_bench
  omp_bench="${RUNTIME_OMP_NUM_THREADS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 16)}"
  if $SMOKE; then repeats=2; fi
  for spec in "10000:N1e4_r50" "100000:N1e5_r50" "1000000:N1e6_r50"; do
    local n="${spec%%:*}"
    local tag="${spec##*:}"
    if $SMOKE && [ "$n" != "10000" ]; then
      _log "SMOKE skip runtime N=$n"
      continue
    fi
    local out="$MAIN_RT_DIR/${tag}.txt"
    _log "BENCH N=$n repeats=$repeats OMP=$omp_bench → $out"
    local dims=(2 16 64 256 1024 2048)
    if $SMOKE; then dims=(2 64); fi
    (
      export OMP_NUM_THREADS="$omp_bench"
      export OPENBLAS_NUM_THREADS=1
      export MKL_NUM_THREADS=1
      uv run python scripts/benchmark.py --n "$n" --repeats "$repeats" --d "${dims[@]}"
    ) >"$out" 2>&1 || _log "FAIL runtime $tag (see $out)"
  done
}

run_ablation_norepair() {
  _log "ABLATION: NoRepair / speculate_only → $ABL_DIR"
  local out="$ABL_DIR/speculate_baseline_all9.txt"
  local rs=(0 1 2 3 4 5 6 7 8 9)
  local only_args=()
  if $SMOKE; then
    out="$ABL_DIR/speculate_baseline_smoke.txt"
    rs=(0 1)
    only_args=(--only mnist,gauss_2d)
  elif [ -n "$ONLY" ]; then
    only_args=(--only "$ONLY")
  fi
  uv run python scripts/compare_speculate_baseline.py \
    --random-states "${rs[@]}" \
    "${only_args[@]}" \
    --skip-missing-data \
    >"$out" 2>&1 || _log "FAIL NoRepair ablation (see $out)"
  _log "wrote $out"
}

run_ablation_scaling() {
  _log "ABLATION: strong scaling → $ABL_DIR"
  local out="$ABL_DIR/strong_scaling_N1e6_d256.txt"
  local n=1000000 d=256 repeats=5
  local threads=(1 2 4 8 10)
  if $SMOKE; then
    out="$ABL_DIR/strong_scaling_smoke.txt"
    n=20000
    d=32
    repeats=2
    threads=(1 2)
  fi
  uv run python scripts/strong_scaling.py \
    --n "$n" --d "$d" --repeats "$repeats" --threads "${threads[@]}" \
    >"$out" 2>&1 || _log "FAIL strong scaling (see $out)"
  _log "wrote $out"
}

_log "mode=$MODE smoke=$SMOKE repo=$REPO"

case "$MODE" in
  smoke)
    run_main_datasets
    run_main_runtime
    run_ablation_norepair
    run_ablation_scaling
    ;;
  main)
    run_main_datasets
    run_main_runtime
    ;;
  ablation)
    run_ablation_norepair
    run_ablation_scaling
    ;;
  all)
    run_main_datasets
    run_main_runtime
    run_ablation_norepair
    run_ablation_scaling
    ;;
esac

_log "done"
echo ""
echo "Artifacts:"
echo "  main datasets : $MAIN_DS_DIR"
echo "  main runtime  : $MAIN_RT_DIR"
echo "  ablation      : $ABL_DIR"
