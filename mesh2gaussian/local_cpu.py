"""Native CPU backend for the shared local-observation per-index kernels.

A C++17 compiler builds the same kernels as the CUDA backend without CUDA
headers or nvcc. OpenMP is optional; no GPU resources are created.
"""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import fcntl
import hashlib
import os
import platform
import subprocess
import tempfile
import time

import numpy as np
from .texture_cuda import LEAF_DTYPE, ptr
from .texture_pyramid import QUAD_WEIGHT
from .texture_pack_cuda import CudaFrameCache
from .texture_query_cuda import CudaPyramid, LazyCudaPyramid
from .local_cuda import LazyDisplayPyramid

V, I, D = ct.c_void_p, ct.c_int, ct.c_double


def cpu_threads():
    requested = int(os.environ.get("MESH2GS_CPU_THREADS", min(8, os.cpu_count() or 1)))
    if requested < 1:
        raise ValueError("MESH2GS_CPU_THREADS must be positive")
    return requested


@lru_cache(maxsize=3)
def _library(kind):
    sources = {
        "geometry": "texture_partition_cuda.cu",
        "query": "texture_query_cuda.cu",
        "pack": "texture_pack_cuda.cu",
    }
    source = Path(__file__).with_name(sources[kind])
    header = source.with_name("kernel_execution.h")
    compiler = os.environ.get("CXX", "g++")
    flags = ("-x", "c++", "-DM2G_CPU", "-std=c++17", "-O3",
             "-fPIC", "-shared", "-ffp-contract=off")
    cache = Path(os.environ.get("MESH2GS_NATIVE_CACHE_DIR",
                 Path(os.environ.get("RUNTIME", Path.home()/".cache/mesh2gaussian"))/"native"))
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(source.read_bytes()+header.read_bytes()+b"".join(source.with_name(h).read_bytes() for h in ("partition_geometry.h","partition_cut.h"))+
                         repr((compiler, flags, platform.machine())).encode()).hexdigest()[:24]
    binary = cache/f"local-observation-cpu-{kind}-{key}.so"
    with (cache/f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            with tempfile.TemporaryDirectory(dir=cache) as folder:
                out = Path(folder)/"kernel.so"
                cmd = [compiler, *flags, "-fopenmp", str(source), "-o", str(out)]
                run = subprocess.run(cmd, text=True, capture_output=True)
                if run.returncode:
                    # A serial build also works on compilers without OpenMP.
                    subprocess.run([compiler, *flags, str(source), "-o", str(out)], check=True)
                out.replace(binary)
    lib = ct.CDLL(str(binary))
    lib.m2g_set_threads.argtypes = [I]
    lib.m2g_set_threads.restype = None
    lib.m2g_set_threads(cpu_threads())
    return lib


@lru_cache(maxsize=1)
def geometry_library():
    lib = _library("geometry")
    lib.m2g_cuda_error.restype = ct.c_char_p
    lib.m2g_cuda_local_split.argtypes = [V,V,V,V,I,D,D,V,V,V,V]
    lib.m2g_cuda_local_split.restype = I
    lib.m2g_reference_cut_batch.argtypes = [V,V,V,I,V,V]
    lib.m2g_reference_cut_batch.restype = I
    lib.m2g_cuda_direct_colors.argtypes = [V,I,V,I,I,V,V]
    lib.m2g_cuda_direct_colors.restype = I
    lib.m2g_cuda_colors.argtypes = [V,V,I,V,I,I,V,V]
    lib.m2g_cuda_colors.restype = I
    return lib


@lru_cache(maxsize=1)
def query_library():
    lib = _library("query")
    lib.m2g_query_error.restype = ct.c_char_p
    lib.m2g_query_create.argtypes = [ct.POINTER(V),V,V,I,I,V]
    lib.m2g_query_create.restype = V
    lib.m2g_query_create_rgb.argtypes = [V,I,I,I,V]
    lib.m2g_query_create_rgb.restype = V
    lib.m2g_query_copy_level.argtypes = [V,I,V,ct.c_size_t]
    lib.m2g_query_copy_level.restype = I
    lib.m2g_query_destroy.argtypes = [V]
    lib.m2g_query_destroy.restype = None
    lib.m2g_query_batch.argtypes = [V,V,V,I,V,V]
    lib.m2g_query_batch.restype = I
    lib.m2g_query_colors.argtypes = [V,V,V,I,V]
    lib.m2g_query_colors.restype = I
    return lib


@lru_cache(maxsize=1)
def pack_library():
    lib = _library("pack")
    lib.m2g_pack_error.restype = ct.c_char_p
    lib.m2g_frame_create.argtypes = [V,I,V,V]
    lib.m2g_frame_create.restype = V
    lib.m2g_frame_destroy.argtypes = [V]
    lib.m2g_frame_destroy.restype = None
    lib.m2g_pack_rows.argtypes = [V,V,V,V,V,V,I,D,D,V,V,V,V,V]
    lib.m2g_pack_rows.restype = I
    return lib


def prepare_cpu():
    geometry_library(); query_library(); pack_library()


def cpu_cut_batch(leaves, mappings, stats, texture, settings):
    p = np.ascontiguousarray(leaves, dtype=LEAF_DTYPE)
    m = np.ascontiguousarray(mappings, np.float64)
    st = np.ascontiguousarray(stats, np.float64)
    mode = np.ascontiguousarray(texture, np.uint8)
    n = len(p)
    dst = np.empty(n*2, LEAF_DTYPE)
    code = np.zeros(n, np.int32); guard = np.zeros(n, np.int32); dirs = np.zeros(n, np.int32)
    if n:
        lib = geometry_library()
        rc = lib.m2g_cuda_local_split(ptr(p),ptr(m),ptr(st),ptr(mode),n,
                 settings.min_child_fraction,settings.aspect_guard,ptr(dst),ptr(code),ptr(guard),ptr(dirs))
        if rc:
            raise RuntimeError("CPU local split: "+lib.m2g_cuda_error().decode())
    return dst.reshape(n,2),code,guard,dirs


def cpu_direct_colors(uv, texture):
    uv = np.ascontiguousarray(uv, np.float64)
    texture = np.ascontiguousarray(texture, np.float32)
    if uv.shape != (len(uv),3,2) or texture.ndim != 3 or texture.shape[-1] != 3:
        raise ValueError("Invalid CPU direct-color data")
    out = np.empty((len(uv),3), np.float64)
    lib = geometry_library()
    if lib.m2g_cuda_direct_colors(ptr(uv),len(uv),ptr(texture),texture.shape[0],texture.shape[1],ptr(QUAD_WEIGHT),ptr(out)):
        raise RuntimeError("CPU direct colors: "+lib.m2g_cuda_error().decode())
    return out


class CpuFrameCache(CudaFrameCache):
    def __init__(self, triangles):
        super().__init__(triangles,kernel_library=pack_library,device="cpu")


class CpuPyramid(CudaPyramid):
    _library = staticmethod(query_library)


class _CpuPyramidMixin:
    def device(self):
        if self.gpu is None:
            tick = time.perf_counter()
            self.gpu = CpuPyramid.from_rgb(self.rgb,self.boundary_level)
            self.device_build_seconds += time.perf_counter()-tick
        return self.gpu


class LazyCpuPyramid(_CpuPyramidMixin,LazyCudaPyramid):
    pass


class LazyCpuDisplayPyramid(_CpuPyramidMixin,LazyDisplayPyramid):
    pass
