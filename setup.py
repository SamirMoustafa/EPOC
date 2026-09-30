"""Build configuration for parallel-online-minibatch-dp-means.

The C++ extension compiles automatically during install.
Build flags (OpenMP + GEMM) are resolved by BuildFlags — subclass Backend
to add future accelerators (e.g. CudaGemm) and register in BuildFlags.gemm.
Backend selection is logged to build/setup.log (not shown by uv/pip).

    uv sync                   # install deps + build extension
    uv pip install -e .       # rebuild after changes to cpp/*.cpp
    uv run pytest tests/ -v   # run test suite

GEMM backend (rebuild with ``uv pip install -e .`` after installing BLAS; stale .so keeps old linkage):

Linux (MKL):

    pkg-config --exists mkl-dynamic-lp64-seq
    uv pip install -e .
    grep mkl build/setup.log
    ldd parallel_online_minibatch_dp_means/_solver_cpp*.so | grep mkl

macOS (Accelerate; brew install libomp for OpenMP):

    uv pip install -e .
    grep accelerate build/setup.log
    otool -L parallel_online_minibatch_dp_means/_solver_cpp*.so | grep Accelerate
"""

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

_BUILD_LOG = Path(__file__).resolve().parent / "build" / "setup.log"


def _log_build(message: str) -> None:
    """Append a line to build/setup.log (uv/pip hide setup.py stdout)."""
    _BUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _BUILD_LOG.open("a", encoding="utf-8") as log:
        log.write(message + "\n")


@dataclass(frozen=True)
class Flags:
    compile: tuple[str, ...] = ()
    link: tuple[str, ...] = ()

    def __add__(self, other: "Flags") -> "Flags":
        return Flags(self.compile + other.compile, self.link + other.link)


class Backend:
    """One build-time accelerator probe. Subclass and add to BuildFlags.gemm."""

    name: str = "unknown"

    def probe(self) -> Flags | None:
        raise NotImplementedError

    def log_enabled(self) -> str:
        return f"setup.py: enabled ({self.name})"


class OpenMP(Backend):
    """Required on every platform (libomp on macOS, -fopenmp elsewhere)."""

    name = "openmp"

    def probe(self) -> Flags:
        if sys.platform == "darwin":
            try:
                libomp = subprocess.check_output(["brew", "--prefix", "libomp"], text=True, stderr=subprocess.DEVNULL).strip()
            except (subprocess.CalledProcessError, FileNotFoundError):
                libomp = ""
            if libomp and os.path.isdir(libomp):
                return Flags(("-Xpreprocessor", "-fopenmp", f"-I{libomp}/include"), (f"-L{libomp}/lib", "-lomp"))
            raise RuntimeError("OpenMP requires libomp on macOS. Install it with: brew install libomp")
        return Flags(("-fopenmp",), ("-fopenmp",))


class AppleAccelerate(Backend):
    """macOS Apple Accelerate (CBLAS GEMM)."""

    name = "accelerate"

    def probe(self) -> Flags | None:
        if sys.platform != "darwin":
            return None
        return Flags(("-DHAS_CBLAS=1",), ("-framework", "Accelerate"))

    def log_enabled(self) -> str:
        return "setup.py: CBLAS GEMM enabled (accelerate)"


class PkgConfigGemm(Backend):
    """GEMM via pkg-config. Set name, pkg, and optional extra_compile / embed_rpath on subclass."""

    name: str
    pkg: str
    extra_compile: tuple[str, ...] = ()
    embed_rpath: bool = False

    def probe(self) -> Flags | None:
        try:
            cflags = subprocess.check_output(["pkg-config", "--cflags", self.pkg], text=True, stderr=subprocess.DEVNULL).split()
            libs = subprocess.check_output(["pkg-config", "--libs", self.pkg], text=True, stderr=subprocess.DEVNULL).split()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        link = list(libs)
        if self.embed_rpath:
            link.extend(_rpath_from_libs(libs))
        return Flags(("-DHAS_CBLAS=1", *cflags, *self.extra_compile), tuple(link))

    def log_enabled(self) -> str:
        return f"setup.py: CBLAS GEMM enabled ({self.name} via pkg-config)"


class MklGemm(PkgConfigGemm):
    name = "mkl"
    pkg = "mkl-dynamic-lp64-seq"
    extra_compile = ("-DBLAS_MKL=1",)
    embed_rpath = True


class OpenBlasGemm(PkgConfigGemm):
    name = "openblas"
    pkg = "openblas"


class BlasGemm(PkgConfigGemm):
    name = "blas"
    pkg = "blas"


# Future: class CudaGemm(Backend): ... — insert CudaGemm() first in BuildFlags.gemm_linux.
class BuildFlags:
    """Resolve OpenMP (required) + first available GEMM backend (optional)."""

    # -O3 without -ffast-math: full optimization, IEEE semantics preserved
    # (required for the bit-exactness guarantee of epoc vs online).
    BASE = Flags(("-std=c++17", "-O3"), ())

    gemm_darwin: tuple[Backend, ...] = (AppleAccelerate(), MklGemm(), OpenBlasGemm(), BlasGemm())
    gemm_linux: tuple[Backend, ...] = (MklGemm(), OpenBlasGemm(), BlasGemm())

    @classmethod
    def _gemm_chain(cls) -> tuple[Backend, ...]:
        return cls.gemm_darwin if sys.platform == "darwin" else cls.gemm_linux

    @classmethod
    def _detect_gemm(cls) -> Flags:
        for backend in cls._gemm_chain():
            if flags := backend.probe():
                _log_build(backend.log_enabled())
                return flags
        _log_build("setup.py: CBLAS GEMM disabled (no BLAS found; using naive distance loops)")
        return Flags()

    @classmethod
    def for_extension(cls) -> tuple[list[str], list[str]]:
        _BUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
        _BUILD_LOG.write_text(f"parallel-online-minibatch-dp-means build ({sys.platform})\n", encoding="utf-8")
        omp = OpenMP().probe()
        _log_build(f"OpenMP enabled ({OpenMP.name})")
        flags = cls.BASE + omp + cls._detect_gemm()
        return list(flags.compile), list(flags.link)


def _rpath_from_libs(libs: list[str]) -> list[str]:
    rpaths: list[str] = []
    i = 0
    while i < len(libs):
        if libs[i].startswith("-L"):
            rpaths.append(f"-Wl,-rpath,{libs[i][2:]}")
        elif libs[i] == "-L" and i + 1 < len(libs):
            rpaths.append(f"-Wl,-rpath,{libs[i + 1]}")
            i += 1
        i += 1
    return rpaths


_compile, _link = BuildFlags.for_extension()

ext_modules = [
    Pybind11Extension(
        "parallel_online_minibatch_dp_means._solver_cpp",
        [
            "cpp/module.cpp",
            "cpp/online_solver.cpp",
            "cpp/epoc_solver.cpp",
            "cpp/gemm_epoc_solver.cpp",
            "cpp/minibatch_solver.cpp",
            "cpp/parallel_dp_solver.cpp",
            "cpp/dace_solver.cpp",
            "cpp/ddp_nopar_solver.cpp",
            "cpp/maotai_dpmeans_solver.cpp",
        ],
        include_dirs=["cpp"],
        extra_compile_args=_compile,
        extra_link_args=_link,
    )
]

cmdclass: dict = {}


def _find_nvcc() -> str | None:
    """nvcc via CUDA_HOME env, common toolkit paths, then PATH."""
    cuda_home = os.environ.get("CUDA_HOME")
    candidates = [Path(cuda_home) / "bin" / "nvcc"] if cuda_home else []
    candidates += [Path(p) / "bin" / "nvcc" for p in ("/usr/local/cuda", "/opt/cuda")]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("nvcc")
    return found


def cuda_buildable() -> bool:
    """True only when the optional GemmEPOC CUDA extension can be built.

    EPOC_FORCE_CPU=1/true/yes skips the probe entirely. nvcc must be found via
    CUDA_HOME, the common toolkit paths, or PATH. (torch availability in the
    build environment is handled by build_backend.py, which adds torch to the
    isolated build requirements only when nvcc exists.)"""
    if os.environ.get("EPOC_FORCE_CPU", "").lower() in ("1", "true", "yes"):
        return False
    return _find_nvcc() is not None


if cuda_buildable():
    try:
        from torch.utils.cpp_extension import CUDAExtension, BuildExtension, CUDA_HOME
    except ImportError:
        print(
            "parallel-online-minibatch-dp-means: nvcc found but torch is not available "
            "in the build environment; installing PyTorch-only package (build via uv, "
            "or with --no-build-isolation, to get the CUDA extension).",
            file=sys.stderr,
        )
    else:
        if CUDA_HOME is None:
            nvcc = _find_nvcc()
            if nvcc:
                os.environ["CUDA_HOME"] = str(Path(nvcc).parent.parent)
        # Portable fatbin: Ampere+ cubins + forward PTX (covers GB10 sm_121 via
        # JIT). No Blackwell-only sm_*a / compute_*f Tensor Core targets.
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;9.0;10.0;12.0+PTX")
        # C++20 required: nvcc -std=c++17 fails against PyTorch 2.13+ headers
        # (same finding as the reference package's upstream fix). The
        # _solver_cpp extension above keeps C++17 — separate translation-unit
        # set, untouched.
        ext_modules.append(
            CUDAExtension(
                "parallel_online_minibatch_dp_means.gemm_epoc_cuda",
                sources=[
                    "cpp/cuda/torch/bindings.cpp",
                    "cpp/cuda/torch/gemm_epoc_driver.cpp",
                    "cpp/cuda/kernels/two_best.cu",
                    "cpp/cuda/kernels/meta.cu",
                    "cpp/cuda/kernels/aggregate_dispatch.cu",
                    "cpp/cuda/kernels/aggregate_privatize.cu",
                    "cpp/cuda/kernels/aggregate_sort_inverse.cu",
                    "cpp/cuda/kernels/repair.cu",
                    "cpp/cuda/kernels/birth.cu",
                    "cpp/cuda/kernels/commit.cu",
                ],
                include_dirs=["cpp/cuda/torch", "cpp/cuda/kernels"],
                extra_compile_args={
                    "cxx": ["-O3", "-std=c++20"],
                    "nvcc": ["-O3", "-std=c++20"],
                },
            )
        )
        cmdclass = {"build_ext": BuildExtension}
else:
    force_cpu = os.environ.get("EPOC_FORCE_CPU", "").lower() in ("1", "true", "yes")
    if not force_cpu:
        print(
            "parallel-online-minibatch-dp-means: CUDA toolkit / nvcc not found; "
            "installing PyTorch-only package (set EPOC_FORCE_CPU=1 to silence).",
            file=sys.stderr,
        )

setup(ext_modules=ext_modules, cmdclass=cmdclass)
