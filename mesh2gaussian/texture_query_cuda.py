"""CUDA batched queries for the original texture sum-pyramid semantics."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import fcntl,hashlib,os,subprocess,tempfile,time
from threading import Lock
import numpy as np
from .texture_cuda import LEAF_DTYPE,ptr
from .texture_pyramid import QUAD_WEIGHT
_SOURCE=Path(__file__).with_name('texture_query_cuda.cu')
V=ct.c_void_p
I=ct.c_int

@lru_cache(maxsize=1)
def library():
    nvcc=os.environ.get('NVCC','nvcc');arch=os.environ.get('MESH2GS_CUDA_ARCH','sm_80')
    flags=('-std=c++17','-O3','--fmad=false','-arch='+arch,'-Xcompiler=-fPIC','-shared')
    cache=Path(os.environ.get('RUNTIME',Path.home()/'.cache/mesh2gaussian'))/'native_cuda'
    cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(_SOURCE.read_bytes()+b"".join(_SOURCE.with_name(h).read_bytes() for h in ("kernel_execution.h", "partition_geometry.h", "partition_cut.h", "resident_refine.h"))+repr((nvcc,flags)).encode()).hexdigest()[:24]
    so=cache/f'texture_query_cuda-{key}.so'
    with (cache/f'{key}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                tmp=Path(work)/'query.so';subprocess.run([nvcc,*flags,str(_SOURCE),'-o',str(tmp)],check=True)
                tmp.replace(so)
    l=ct.CDLL(str(so))
    l.m2g_query_error.restype=ct.c_char_p
    l.m2g_query_create.argtypes=[ct.POINTER(V),V,V,I,I,V];l.m2g_query_create.restype=V
    l.m2g_query_create_rgb.argtypes=[V,I,I,I,V];l.m2g_query_create_rgb.restype=V
    l.m2g_query_copy_level.argtypes=[V,I,V,ct.c_size_t];l.m2g_query_copy_level.restype=I
    l.m2g_query_destroy.argtypes=[V];l.m2g_query_destroy.restype=None
    l.m2g_query_batch.argtypes=[V,V,V,I,V,V];l.m2g_query_batch.restype=I
    l.m2g_query_colors.argtypes=[V,V,V,I,V];l.m2g_query_colors.restype=I
    l.m2g_query_create_color_rgb.argtypes=[V,I,I,V];l.m2g_query_create_color_rgb.restype=V
    l.m2g_query_direct_colors.argtypes=[V,V,I,V];l.m2g_query_direct_colors.restype=I
    l.m2g_resident_refine.argtypes=[V,V,V,I,V,V,I,V,V,V,I,ct.POINTER(V),ct.POINTER(ct.c_int64),ct.POINTER(V),ct.POINTER(ct.c_int64),V,ct.POINTER(ct.c_double)]
    l.m2g_resident_refine.restype=I
    l.m2g_resident_free.argtypes=[V];l.m2g_resident_free.restype=None
    return l

class CudaPyramid:
    @staticmethod
    def _library():return library()
    def __init__(self,pyramid):
        self.handle=None;self.lib=self._library();self.scratch_bytes=0
        levels=[np.ascontiguousarray(x,np.float32) for x in pyramid.levels]
        p=(V*len(levels))(*(ptr(x) for x in levels))
        h=np.array([x.shape[0] for x in levels],np.int32);w=np.array([x.shape[1] for x in levels],np.int32)
        self.handle=self.lib.m2g_query_create(p,ptr(h),ptr(w),len(levels),pyramid.boundary_level,ptr(QUAD_WEIGHT))
        if not self.handle:raise RuntimeError('CUDA texture pyramid upload: '+self.lib.m2g_query_error().decode())
    @classmethod
    def from_rgb(cls,rgb,boundary_level):
        self=cls.__new__(cls);self.handle=None;self.lib=self._library();self.scratch_bytes=0
        rgb=np.ascontiguousarray(rgb,np.float32)
        if rgb.ndim!=3 or rgb.shape[-1]!=3:raise ValueError('Invalid CUDA RGB texture')
        self.handle=self.lib.m2g_query_create_rgb(ptr(rgb),rgb.shape[0],rgb.shape[1],boundary_level,ptr(QUAD_WEIGHT))
        if not self.handle:raise RuntimeError('CUDA texture pyramid build: '+self.lib.m2g_query_error().decode())
        return self
    def copy_level(self,level,shape):
        out=np.empty(shape,np.float32)
        if self.lib.m2g_query_copy_level(self.handle,level,ptr(out),out.size):
            raise RuntimeError('CUDA texture pyramid copy: '+self.lib.m2g_query_error().decode())
        return out
    def close(self):
        if self.handle:
            self.lib.m2g_query_destroy(self.handle);self.handle=None
    def __del__(self):
        try:self.close()
        except Exception:pass
    def query(self,leaves,mappings):
        leaves=np.ascontiguousarray(leaves,dtype=LEAF_DTYPE);mappings=np.ascontiguousarray(mappings,np.float64)
        n=len(leaves)
        self.scratch_bytes=max(self.scratch_bytes,n*(LEAF_DTYPE.itemsize+6*8+7*8+4))
        if mappings.shape!=(n,6):raise ValueError('Invalid CUDA texture mappings')
        out=np.empty((n,7),np.float64);modes=np.empty(n,np.int32)
        if n:
            rc=self.lib.m2g_query_batch(self.handle,ptr(leaves),ptr(mappings),n,ptr(out),ptr(modes))
            if rc:raise RuntimeError('CUDA texture query: '+self.lib.m2g_query_error().decode())
        return out,modes
    def colors(self,leaves,mappings):
        leaves=np.ascontiguousarray(leaves,dtype=LEAF_DTYPE);mappings=np.ascontiguousarray(mappings,np.float64)
        n=len(leaves)
        if mappings.shape!=(n,6):raise ValueError('Invalid CUDA color mappings')
        self.scratch_bytes=max(self.scratch_bytes,n*(LEAF_DTYPE.itemsize+6*8+7*8+4))
        out=np.empty((n,3),np.float64)
        if n and self.lib.m2g_query_colors(self.handle,ptr(leaves),ptr(mappings),n,ptr(out)):
            raise RuntimeError('CUDA resident colors: '+self.lib.m2g_query_error().decode())
        return out

def cached_pyramid(pyramid):
    """Device resources follow the existing bounded per-image CPU cache lifetime."""
    if isinstance(pyramid,LazyCudaPyramid):return pyramid.device()
    value=getattr(pyramid,'_cuda_query_pyramid',None)
    if value is None:
        value=CudaPyramid(pyramid);pyramid._cuda_query_pyramid=value
    return value


class LazyCudaPyramid:
    # CPU pyramid is materialized only for the original exceptional-query path.
    def __init__(self,rgb,boundary_level,native):
        self.rgb=rgb;self.boundary_level=boundary_level;self.native=native
        self.cpu=None;self.gpu=None;self._lock=Lock();self.queries=0;self.fallback_queries=0
        self.device_build_seconds=0.;self.cpu_build_seconds=0.
    @property
    def nbytes(self):
        n=0
        if self.gpu is not None:
            n+=self.gpu.scratch_bytes
            h,w=self.rgb.shape[:2];level=0
            while True:
                n+=h*w*7*4
                if 0<level<=self.boundary_level:n+=h*(w+1)*7*8
                if h==1 and w==1:break
                h=(h+1)//2;w=(w+1)//2;level+=1
        if self.cpu is not None:n+=self.cpu.nbytes
        return n
    def device(self):
        if self.gpu is None:
            t=time.perf_counter();self.gpu=CudaPyramid.from_rgb(self.rgb,self.boundary_level)
            self.device_build_seconds+=time.perf_counter()-t
        return self.gpu
    def _cpu(self):
        if self.cpu is None:
            from .texture_pyramid import TexturePyramid
            t=time.perf_counter();self.cpu=TexturePyramid(self.rgb,self.boundary_level,native=self.native)
            self.cpu_build_seconds+=time.perf_counter()-t
        return self.cpu
    def query(self,p):
        cpu=self._cpu();q0,f0=cpu.queries,cpu.fallback_queries
        value=cpu.query(p)
        self.queries+=cpu.queries-q0;self.fallback_queries+=cpu.fallback_queries-f0
        return value
    def quadrature(self,*a,**kw):return self._cpu().quadrature(*a,**kw)
    def color_quadrature_batch(self,*a,**kw):return self._cpu().color_quadrature_batch(*a,**kw)
