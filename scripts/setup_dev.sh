#!/usr/bin/env bash
# setup_dev.sh — reproducible dev environment setup
# Run once after cloning or after wiping .venv.
#
# Usage:
#   bash scripts/setup_dev.sh
#
# Prerequisites:
#   - uv  (https://docs.astral.sh/uv/)
#   - C/C++ toolchain (for pybind11 / Cython builds)

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Git submodules ==="
git submodule update --init --recursive

echo ""
echo "=== 2. Create / sync venv (Python 3.10) ==="
uv venv --python 3.10 --allow-existing

echo ""
echo "=== 3. Install build deps + sklearn FIRST (pdc-dp-means Cython needs sklearn .pxd headers) ==="
uv pip install \
    "Cython>=0.29,<3" \
    "numpy>=1.26,<2" \
    "scikit-learn>=1.2,<1.3" \
    setuptools wheel

echo ""
echo "=== 4. Install pdc-dp-means from submodule (editable, no build isolation) ==="
uv pip install --no-build-isolation -e dependencies/pdc-dp-means

echo ""
echo "=== 5. Install remaining dev deps ==="
uv pip install \
    "annoy>=1.17" \
    pandas \
    ruff pytest \
    matplotlib prettytable scipy

echo ""
echo "=== 6. Install main project (editable) ==="
uv pip install "pybind11>=2.11"
uv pip install --no-build-isolation -e .

echo ""
echo "=== 7. Verify smoke test ==="
echo ""
echo "=== 8. Smoke test (all 11 methods from experiments.tex) ==="
SMOKE_SCRIPT="$REPO_ROOT/_smoke_test_tmp.py"
cat > "$SMOKE_SCRIPT" <<'PYEOF'
import numpy as np

# 1. K-Means
from sklearn.cluster import KMeans, MiniBatchKMeans
KMeans(n_clusters=3, n_init=5, random_state=0).fit(np.random.randn(100, 2))
print("1. KMeans OK")

# 2. MiniBatch K-Means
MiniBatchKMeans(n_clusters=3, random_state=0).fit(np.random.randn(100, 2))
print("2. MiniBatchKMeans OK")

# 3. DP-Means (C++ maotai engine)
from parallel_online_minibatch_dp_means import fit_maotai_dp
X = np.random.randn(100, 2).astype(np.float64)
fit_maotai_dp(X, lambda_=1.0, max_iter=10, seed=42)
print("3. DP-Means (C++ maotai) OK")

# 4. DC-DP-Means (C++ ddp_nopar engine)
from parallel_online_minibatch_dp_means import fit_ddp_nopar
X2 = np.random.randn(200, 2).astype(np.float64)
fit_ddp_nopar(X2, lambda_=1.0, max_iter=3)
print("4. DC-DP-Means (C++) OK")

# 5. P-DP-Means (C++ engine — no multiprocessing, safe at module level)
from parallel_online_minibatch_dp_means import fit_parallel_dp, fit_dace
fit_parallel_dp(X2, lambda_=1.0, max_iter=3, num_threads=2)
print("5. P-DP-Means OK")

# 6. PDC-DP-Means (pip package — serial)
from pdc_dp_means import DPMeans, MiniBatchDPMeans
DPMeans(n_clusters=1, delta=1.0).fit(X2)
print("6. PDC-DP-Means OK")

# 9. MiniBatch PDC-DP-Means (serial partial_fit)
import data
inst = data.make_instance(seed=0)
mb = MiniBatchDPMeans(n_clusters=1, delta=1.0, batch_size=100, random_state=0)
for idx in inst.batches[:5]:
    mb.partial_fit(np.array([inst.features[i] for i in idx]))
print("9. MiniBatch PDC-DP-Means OK")

# 10-11. Online / EPOC (serial C++ extension — no Python multiprocessing)
from parallel_online_minibatch_dp_means import MiniBatchPDCDPMeans
for num, variant in [(10, "online"), (11, "epoc")]:
    m = MiniBatchPDCDPMeans(lambda_=1.0, maximum_centroids=20, variant=variant)
    for idx in inst.batches[:5]:
        m.partial_fit(np.array([inst.features[i] for i in idx]))
    print(f"{num}. {variant.capitalize()} OK")

# 7. DACE (C++ engine — no multiprocessing, safe at module level)
fit_dace(X2, lambda_=1.0, num_partitions=2, subroutine="maotai", num_threads=2)
print("7. DACE OK")

# 8. DACE-PDC-DP-Means (C++ engine — no multiprocessing, safe at module level)
fit_dace(X2, lambda_=1.0, num_partitions=2, subroutine="sklearn", num_threads=2, seed=42)
print("8. DACE-PDC-DP-Means OK")

print("\nAll 11 methods from experiments.tex smoke-tested OK.")
PYEOF
"$REPO_ROOT/.venv/bin/python" "$SMOKE_SCRIPT"
rm -f "$SMOKE_SCRIPT"

echo ""
echo "Setup complete."
