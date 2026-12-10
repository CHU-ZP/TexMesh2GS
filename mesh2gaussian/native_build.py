"""Compile and locate the C ABI libraries used by the CPU and CUDA backends."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import errno
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
SUFFIX = ".dll" if WINDOWS else ".so"
SOURCES = {
    "exact": "texture_partition_native.cpp",
    "geometry": "texture_partition_cuda.cu",
    "query": "texture_query_cuda.cu",
    "pack": "texture_pack_cuda.cu",
}


@contextmanager
def _build_lock(path):
    with path.open("a+b") as stream:
        if WINDOWS:
            import msvcrt
            # Windows permits locking one byte beyond EOF. Closing releases it.
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _compiler_flags(kind, device):
    if device == "cuda":
        arch = os.environ.get("MESH2GS_CUDA_ARCH", "sm_80")
        host_flag = "-Xcompiler=/fp:strict" if WINDOWS else "-Xcompiler=-fPIC"
        return os.environ.get("NVCC", "nvcc"), ["-std=c++17", "-O3", "--fmad=false",
                                                "-arch=" + arch, host_flag, "-shared"]
    if WINDOWS:
        flags = ["/nologo", "/std:c++17", "/O2", "/fp:strict", "/EHsc", "/MD", "/LD", "/TP"]
        if kind != "exact":
            flags.extend(["/DM2G_CPU", "/openmp"])
        return os.environ.get("CXX", "cl"), flags
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off"]
    if kind != "exact":
        flags += ["-x", "c++", "-DM2G_CPU", "-fopenmp"]
    return os.environ.get("CXX", "g++"), flags


def compile_library(kind, device, output, *, env=None):
    compiler, flags = _compiler_flags(kind, device)
    if env is not None:
        # Windows CreateProcess searches the parent PATH before applying env.
        compiler = shutil.which(compiler, path=env["PATH"]) or compiler
    source = ROOT / SOURCES[kind]
    output = Path(output).resolve()
    output_arg = ["/Fe:" + str(output)] if WINDOWS and device == "cpu" else ["-o", str(output)]
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        # cl and nvcc emit auxiliary object/import files in their working directory.
        try:
            subprocess.run([compiler, *flags, str(source), *output_arg], cwd=work, env=env, check=True)
        except subprocess.CalledProcessError:
            if "-fopenmp" not in flags:
                raise
            flags.remove("-fopenmp")
            subprocess.run([compiler, *flags, str(source), *output_arg], cwd=work, env=env, check=True)


@lru_cache(maxsize=None)
def library_path(kind, device):
    if WINDOWS and device == "cpu":
        packaged = ROOT / "_native" / (kind + SUFFIX)
        if packaged.is_file():
            return packaged
    default = (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "mesh2gs" if WINDOWS
               else Path.home() / ".cache" / "mesh2gaussian")
    cache = Path(os.environ.get("RUNTIME", default)) / ("native_cuda" if device == "cuda" else "native")
    if device == "cpu":
        cache = Path(os.environ.get("MESH2GS_NATIVE_CACHE_DIR", cache))
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    compiler, flags = _compiler_flags(kind, device)
    compiler_path = shutil.which(compiler)
    if not compiler_path:
        raise FileNotFoundError(f"{compiler} is required to build the {device} library for {kind}")
    digest = hashlib.sha256(repr((platform.system(), platform.machine(), compiler_path,
                                  os.stat(compiler_path).st_mtime_ns, flags)).encode())
    for source in [ROOT / SOURCES[kind], *sorted(ROOT.glob("*.h"))]:
        digest.update(source.read_bytes())
    key = digest.hexdigest()[:24]
    binary = cache / f"{kind}-{key}{SUFFIX}"
    with _build_lock(cache / f"{key}.lock"):
        if not binary.exists():
            with tempfile.TemporaryDirectory(dir=cache) as folder:
                built = Path(folder) / (kind + SUFFIX)
                compile_library(kind, device, built)
                built.replace(binary)
    return binary
