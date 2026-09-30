"""Optional native CUDA extension for GemmEPOC (soft import).

The extension ``parallel_online_minibatch_dp_means.gemm_epoc_cuda`` is built
only when nvcc is found at install time. Importing this module must never
raise; a missing extension just means ``cuda_extension_available()`` is False
and ``GemmEPOC`` uses the pure-PyTorch path.

Build/rebuild:
- Force a CPU-only build (no nvcc probe, no notice):
  ``EPOC_FORCE_CPU=1 uv pip install -e .``
- Rebuild after changing ``cpp/cuda/**`` or the CUDA toolchain (setuptools does
  not detect CUDA source changes):
  ``rm -rf build && uv pip install -e .``
- Debug the aggregate path at runtime:
  ``EPOC_GEMM_AGGREGATE={auto|privatize|sort}``
"""

from __future__ import annotations

import types

cuda_solver: types.ModuleType | None = None
import_attempted = False


def cuda_extension() -> types.ModuleType | None:
    """Return the native extension module, or None when it is not built."""
    global cuda_solver, import_attempted
    if import_attempted:
        return cuda_solver
    import_attempted = True
    try:
        import torch  # noqa: F401  (loads libc10/libtorch so the extension's DT_NEEDED deps resolve)

        from . import gemm_epoc_cuda as module

        cuda_solver = module
    except ImportError:
        cuda_solver = None
    return cuda_solver


def cuda_extension_available() -> bool:
    """True when the native CUDA extension was built and can be imported."""
    return cuda_extension() is not None
