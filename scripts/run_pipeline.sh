#!/usr/bin/env bash
# End-to-end experiment pipeline driver for all 10 datasets.
#
# This is NOT just a sweep runner — it orchestrates the full pipeline:
#   Phase 0  Prepare ImageNet features (one-time GPU preprocessing via
#            prepare_imagenet_features.py); skipped if the cache already exists.
#   Phase 1  Clear each dataset's cache for a fresh run, then run the
#            staged hyperparameter sweep (sweep_hyperparams.py): λ log-grid
#            + discrete polish.
#   Report   Per-dataset logs and an OK/PART/MISS summary at the end.
#
# Failures are logged but do not stop the remaining datasets.
#
# Usage:
#   bash scripts/run_pipeline.sh                          # all datasets
#   bash scripts/run_pipeline.sh --no-imagenet            # skip imagenet prep
#   bash scripts/run_pipeline.sh --only gauss_2d,mnist    # specific datasets
#   bash scripts/run_pipeline.sh --only=gauss_2d,mnist    # (equals form)
#   bash scripts/run_pipeline.sh --keep-cache             # do not delete .cache/*.npz
#   N_TRIALS=16 bash scripts/run_pipeline.sh --only mnist # denser λ grid
#
# Environment variables:
#   N_TRIALS   λ log-grid points per method (default: 12)

set -o pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

# Point HF cache to the data disk — root partition is too small for ImageNet.
export HF_HOME="$REPO/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# sklearn/numpy OpenBLAS is unstable on many-core hosts without a thread cap.
# Keep OpenBLAS single-threaded when OpenMP is used (C++/DACE); nesting both
# floods logs with "Detect OpenMP Loop" and can hang.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

LOGDIR="$REPO/logs"
CACHEDIR="$REPO/.cache"
mkdir -p "$LOGDIR" "$HF_DATASETS_CACHE"

# ---- helpers -----------------------------------------------------------
_ts() { date "+%Y-%m-%d %H:%M:%S"; }

_clear_cache() {
    local prefix="$1"
    rm -f "$CACHEDIR/${prefix}_"*.npz
}

_run_one() {
    local ds="$1"
    local log="$LOGDIR/${ds}.txt"
    local start elapsed rc

    echo "================================================================================"
    echo "[$(_ts)] START  $ds  ->  $log"
    echo "================================================================================"

    # ImageNet sweeps require the one-time feature cache from Phase 0.
    case "$ds" in
        imagenet100|imagenet1k)
            if [ -z "$(ls "$CACHEDIR/${ds}_"*.npz 2>/dev/null)" ]; then
                echo "[$(_ts)] WARN  $ds cache missing — running prep before sweep"
                _prep_imagenet "$ds" || {
                    echo "[$(_ts)] SKIP  $ds  (prep failed, no cache)"
                    return 1
                }
            fi
            ;;
    esac

    # -- fresh cache for this dataset (skipped with --keep-cache) -------------
    # IMPORTANT: never wipe a whole prefix when jobs run in parallel — gauss_2d
    # and gauss_10d share gmm_*.npz, covertype/kddcup99 share tabular_*.npz.
    if $KEEP_CACHE; then
        echo "[$(_ts)] keep-cache: leaving $ds .cache entries in place"
    else
        case "$ds" in
            gauss_2d|gauss_10d)        _clear_cache "gmm" ;;
            mnist)                     _clear_cache "mnist_pca" ;;
            fashion_mnist)             _clear_cache "openml_pca" ;;
            infmnist)                  _clear_cache "mnist8m" ;;
            # ImageNet feature caches are expensive one-time GPU builds — never delete here.
            imagenet100|imagenet1k)    ;;
            covertype|kddcup99)        _clear_cache "tabular" ;;
        esac
    fi

    start=$(date +%s)
    # stdbuf -oL: line-buffer Python/uv output so logs/<ds>.txt updates live on NFS
    stdbuf -oL -eL uv run python scripts/sweep_hyperparams.py --dataset "$ds" --n-lambda "${N_TRIALS:-12}" > "$log" 2>&1
    rc=$?
    elapsed=$(( $(date +%s) - start ))

    if [ $rc -eq 0 ]; then
        echo "[$(_ts)] OK     $ds  (${elapsed}s, $(wc -l < "$log") lines)"
    else
        echo "[$(_ts)] FAIL   $ds  rc=$rc  (${elapsed}s) — see $log"
    fi
}

_prep_imagenet() {
    local ds="$1"  # imagenet100 or imagenet1k
    local log="$LOGDIR/prepare_${ds}.txt"
    local start rc

    echo "================================================================================"
    echo "[$(_ts)] PREP   $ds  ->  $log"
    echo "================================================================================"

    start=$(date +%s)
    uv run python scripts/prepare_imagenet_features.py --dataset "$ds" --device cuda > "$log" 2>&1
    rc=$?

    if [ $rc -eq 0 ]; then
        echo "[$(_ts)] PREP OK $ds  ($(( $(date +%s) - start ))s)"
    else
        echo "[$(_ts)] PREP FAIL $ds  rc=$rc  — sweep will be skipped"
        return 1
    fi
}

# ---- main --------------------------------------------------------------
echo "[$(_ts)] Sweeps starting  |  logs: $LOGDIR"
echo ""

SKIP_IMAGENET=false
ONLY=""
KEEP_CACHE=false

while [ $# -gt 0 ]; do
    case "$1" in
        --no-imagenet) SKIP_IMAGENET=true ;;
        --keep-cache)  KEEP_CACHE=true ;;
        --only=*)      ONLY="${1#--only=}" ;;
        --only)        shift; ONLY="$1" ;;
        *) echo "[$(_ts)] WARN  unknown argument: $1" ;;
    esac
    shift
done

# ---- Phase 0: prep ImageNet (one-time) ---------------------------------
if $SKIP_IMAGENET; then
    echo "[$(_ts)] Skipping ImageNet prep (--no-imagenet)"
else
    for ds in imagenet100 imagenet1k; do
        if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$ds,"* ]]; then continue; fi
        # check if cache already exists
        if [ -n "$(ls "$CACHEDIR/${ds}_"*.npz 2>/dev/null)" ]; then
            echo "[$(_ts)] PREP SKIP $ds  (cache already exists)"
        else
            _prep_imagenet "$ds" || true
        fi
    done
fi
echo ""

# ---- Phase 1: sweep all datasets ---------------------------------------
ALL_DATASETS=(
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

for ds in "${ALL_DATASETS[@]}"; do
    if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$ds,"* ]]; then continue; fi
    _run_one "$ds" || true
    echo ""
done

echo "================================================================================"
echo "[$(_ts)] All sweeps complete."
echo ""
echo "Summary:"
for ds in "${ALL_DATASETS[@]}"; do
    if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$ds,"* ]]; then continue; fi
    log="$LOGDIR/${ds}.txt"
    if [ -f "$log" ]; then
        if grep -q "SUMMARY" "$log" 2>/dev/null; then
            echo "  OK    $ds  ($(wc -l < "$log") lines)"
        else
            echo "  PART  $ds  ($(wc -l < "$log") lines, no summary)"
        fi
    else
        echo "  MISS  $ds  (no log)"
    fi
done
