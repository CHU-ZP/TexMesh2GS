"""Resident CUDA per-triangle frames and fused SH0/Gaussian row packing."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import fcntl,hashlib,os,subprocess,tempfile,time
import numpy as np
from .texture_cuda import ptr
from .io import DTYPE
_SOURCE=Path(__file__).with_name('texture_pack_cuda.cu')
FRAME_DTYPE=np.dtype([('local','f8',(3,2)),('basis','f8',(3,2)),('normal','f8',(3,)),('area','f8'),
                      ('mean','f8',(2,)),('cov','f8',(2,2)),('alt','f8',(3,))],align=True)
assert FRAME_DTYPE.itemsize==200 and DTYPE.itemsize==17*4
V=ct.c_void_p;I=ct.c_int;D=ct.c_double
@lru_cache(maxsize=1)
def library():
    nvcc=os.environ.get('NVCC','nvcc');arch=os.environ.get('MESH2GS_CUDA_ARCH','sm_80')
    flags=('-std=c++17','-O3','--fmad=false','-arch='+arch,'-Xcompiler=-fPIC','-shared')
    cache=Path(os.environ.get('RUNTIME',Path.home()/'.cache/mesh2gaussian'))/'native_cuda'
    cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(_SOURCE.read_bytes()+_SOURCE.with_name("kernel_execution.h").read_bytes()+repr((nvcc,flags)).encode()).hexdigest()[:24]
    so=cache/f'texture_pack_cuda-{key}.so'
    with (cache/f'{key}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                tmp=Path(work)/'pack.so';subprocess.run([nvcc,*flags,str(_SOURCE),'-o',str(tmp)],check=True)
                tmp.replace(so)
    l=ct.CDLL(str(so))
    l.m2g_pack_error.restype=ct.c_char_p
    l.m2g_frame_create.argtypes=[V,I,V,V];l.m2g_frame_create.restype=V
    l.m2g_frame_destroy.argtypes=[V];l.m2g_frame_destroy.restype=None
    l.m2g_pack_rows.argtypes=[V,V,V,V,V,V,I,D,D,V,V,V,V,V];l.m2g_pack_rows.restype=I
    return l
class CudaFrameCache:
    def __init__(self,triangles,*,kernel_library=None,device="cuda"):
        t=time.perf_counter()
        self.handle=None;self.device=device;self.lib=(kernel_library or library)();self.triangles=np.asarray(triangles)
        tri=np.ascontiguousarray(triangles,np.float64)
        if tri.shape!=(len(tri),3,3):raise ValueError('Invalid triangles')
        self.frames=np.empty(len(tri),FRAME_DTYPE);status=np.empty(len(tri),np.int32)
        self.handle=self.lib.m2g_frame_create(ptr(tri),len(tri),ptr(self.frames),ptr(status))
        if not self.handle:raise RuntimeError(self.device.upper()+' frame cache: '+self.lib.m2g_pack_error().decode())
        if status.any():raise ValueError('Degenerate source triangles in CUDA frame cache')
        self.frame_seconds=time.perf_counter()-t;self.pack_seconds=0.;self.fallback_seconds=0.
        self.pack_count=0;self.pack_gpu_rows=0;self.pack_cpu_rows=0;self.status_counts={}
    def close(self):
        if self.handle:self.lib.m2g_frame_destroy(self.handle);self.handle=None
    def __del__(self):
        try:self.close()
        except Exception:pass
    def get(self,lo,hi):
        a=self.frames[lo:hi]
        return tuple(a[k] for k in ('local','basis','normal','area','mean','cov'))
    def pack(self,faces,centers,cov,colors,areas,sigma,opacity):
        from .texture_partition_initialization import _pack
        tick=time.perf_counter()
        faces=np.ascontiguousarray(faces,np.int32);m=np.ascontiguousarray(centers,np.float64);c=np.ascontiguousarray(cov,np.float64)
        rgb=np.ascontiguousarray(colors,np.float64);a=np.ascontiguousarray(areas,np.float64)
        n=len(faces)
        if m.shape!=(n,2) or c.shape!=(n,2,2) or rgb.shape!=(n,3) or a.shape!=(n,):
            raise ValueError('Invalid CUDA row packing data')
        rows=np.empty((n,17),np.float32);bary=np.empty((n,2),np.float64)
        boundary=np.empty(n,np.bool_);fr=np.empty(n,np.bool_);status=np.empty(n,np.int32)
        if n:
            rc=self.lib.m2g_pack_rows(self.handle,ptr(faces),ptr(m),ptr(c),ptr(rgb),ptr(a),
                  n,float(sigma),float(opacity),ptr(rows),ptr(bary),ptr(boundary),ptr(fr),ptr(status))
            if rc:raise RuntimeError(self.device.upper()+' fused pack: '+self.lib.m2g_pack_error().decode())
        rows=rows.view(DTYPE).reshape(-1);bad=status!=0;good=~bad
        nf=int(fr[good].sum());self.pack_count+=1;self.pack_gpu_rows+=int(good.sum());self.pack_cpu_rows+=int(bad.sum())
        for k,v in zip(*np.unique(status,return_counts=True)):self.status_counts[str(k)]=self.status_counts.get(str(k),0)+int(v)
        self.pack_seconds+=time.perf_counter()-tick
        if bad.any():
            tick=time.perf_counter()
            roots,ids=np.unique(faces[bad],return_inverse=True)
            f=self.frames[roots]
            out,b,bd,fr_count=_pack(self.triangles[roots],f['local'],f['basis'],f['normal'],f['area'],ids,
                                 m[bad],c[bad],rgb[bad],a[bad],sigma,opacity)
            rows[bad]=out;bary[bad]=b;boundary[bad]=bd;nf+=fr_count
            self.fallback_seconds+=time.perf_counter()-tick
        if not np.isfinite(rows.view(np.float32)).all():raise ValueError('Nonfinite CUDA pack')
        return rows,bary,boundary,nf
    def report(self):
        return {'frames':len(self.frames),'cuda_frame_seconds':self.frame_seconds,
                'cuda_pack_seconds':self.pack_seconds,'pack_fallback_seconds':self.fallback_seconds,
                'pack_batches':self.pack_count,'cuda_packed_gaussians':self.pack_gpu_rows,
                'cpu_packed_gaussians':self.pack_cpu_rows,'pack_status_counts':self.status_counts}
class PackBuffer:
    """Output in original root order while keeping CUDA launches large."""
    def __init__(self,cache,streams,sigma,opacity,buffered,batch_size=131072):
        self.cache=cache;self.streams=streams;self.sigma=sigma;self.opacity=opacity;self.buffered=buffered
        self.batch_size=batch_size;self.pending=[];self.count=0;self.frozen=0;self.total=0
    def append(self,faces,m,c,col,leaf):
        n=len(faces)
        for start in range(0,n,self.batch_size):
            end=min(n,start+self.batch_size)
            self.pending.append((faces[start:end],m[start:end],c[start:end],col[start:end],leaf[start:end]))
            self.count+=end-start
            if self.count>=self.batch_size:self.flush()
    def flush(self):
        if not self.count:return
        faces,m,c,col,leaf=(np.concatenate(a) for a in zip(*self.pending,strict=True))
        rows,bary,boundary,nf=self.cache.pack(faces,m,c,col,leaf,self.sigma,self.opacity)
        for stream,arr in zip(self.streams,(rows,faces.astype(np.int32,copy=False),bary,boundary),strict=True):
            if self.buffered:stream.write(memoryview(np.ascontiguousarray(arr)).cast('B'))
            else:arr.tofile(stream)
        self.frozen+=nf;self.total+=self.count;self.count=0;self.pending.clear()
