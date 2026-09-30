"""Build backend: setuptools + conditional torch build requirement.

The CUDA extension build needs torch in the isolated build environment, but
torch must stay an optional runtime dependency: a machine without nvcc must
never download it. This hook adds torch to the build requirements only when
nvcc is found (CUDA_HOME env or PATH) and EPOC_FORCE_CPU is not set.

configured via pyproject.toml: build-backend = "build_backend",
backend-path = ["."].
"""

import os
import shutil
from pathlib import Path

from setuptools import build_meta as _orig


def _force_cpu() -> bool:
    return os.environ.get("EPOC_FORCE_CPU", "").lower() in ("1", "true", "yes")


def _nvcc_found() -> bool:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        if (Path(cuda_home) / "bin" / "nvcc").is_file():
            return True
    for candidate in ("/usr/local/cuda", "/opt/cuda"):
        if (Path(candidate) / "bin" / "nvcc").is_file():
            return True
    return shutil.which("nvcc") is not None


def _requirements(config_settings=None):
    reqs = _orig.get_requires_for_build_wheel(config_settings)
    if not _force_cpu() and _nvcc_found():
        reqs = list(reqs) + ["torch"]
    return reqs


def get_requires_for_build_wheel(config_settings=None):
    return _requirements(config_settings)


def get_requires_for_build_editable(config_settings=None):
    return _requirements(config_settings)


prepare_metadata_for_build_wheel = _orig.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = _orig.prepare_metadata_for_build_editable
build_wheel = _orig.build_wheel
build_editable = _orig.build_editable
build_sdist = _orig.build_sdist
get_requires_for_build_sdist = _orig.get_requires_for_build_sdist
