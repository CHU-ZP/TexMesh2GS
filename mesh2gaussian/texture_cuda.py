"""Experimental batched CUDA geometry frontiers and certified leaf quadrature."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import ctypes as ct
import fcntl,hashlib,os,subprocess,tempfile,time
import numpy as np

from .texture_partition import triangle_frames,uv_mapping,decode_statistics,extent_area
from .texture_pyramid import QUAD_WEIGHT,polygon_area

_SOURCE=Path(__file__).with_name('texture_partition_cuda.cu')
LEAF_DTYPE=np.dtype([('root','i4'),('n','i4'),('depth','i4'),('pad','i4'),('key','u8'),
                     ('polygon','f8',(16,2)),('moment','f8',(6,))],align=True)
assert LEAF_DTYPE.itemsize==328
V=ct.c_void_p
D=ct.c_double
I=ct.c_int
@lru_cache(maxsize=1)
def library():
    nvcc=os.environ.get('NVCC','nvcc')
    arch=os.environ.get('MESH2GS_CUDA_ARCH','sm_80')
    flags=('-std=c++17','-O3','--fmad=false','-arch='+arch,'-Xcompiler=-fPIC','-shared')
    cache=Path(os.environ.get('RUNTIME',Path.home()/'.cache/mesh2gaussian'))/'native_cuda'
    cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(_SOURCE.read_bytes()+b"".join(_SOURCE.with_name(h).read_bytes() for h in ("kernel_execution.h", "partition_geometry.h", "partition_cut.h", "resident_refine.h"))+repr((nvcc,flags)).encode()).hexdigest()[:24]
    so=cache/f'texture_partition_cuda-{key}.so'
    with (cache/f'{key}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                tmp=Path(work)/'cuda.so';subprocess.run([nvcc,*flags,str(_SOURCE),'-o',str(tmp)],check=True)
                tmp.replace(so)
    l=ct.CDLL(str(so))
    l.m2g_cuda_error.restype=ct.c_char_p
    l.m2g_cuda_free.argtypes=[V]
    l.m2g_cuda_free.restype=None
    l.m2g_cuda_geometry.argtypes=[V,V,V,I,D,D,D,D,D,D,ct.POINTER(V),ct.POINTER(ct.c_int64),V,V]
    l.m2g_cuda_geometry.restype=I
    l.m2g_cuda_colors.argtypes=[V,V,I,V,I,I,V,V];l.m2g_cuda_colors.restype=I
    l.m2g_cuda_direct_colors.argtypes=[V,I,V,I,I,V,V];l.m2g_cuda_direct_colors.restype=I
    l.m2g_cuda_local_split.argtypes=[V,V,V,V,I,D,D,V,V,V,V]
    l.m2g_cuda_local_split.restype=I
    return l
def ptr(a):return a.ctypes.data
def check(l,rc):
    if rc:raise RuntimeError('CUDA texture partition: '+l.m2g_cuda_error().decode())
def geometry(local,limits,textured,settings):
    local=np.ascontiguousarray(local,np.float64);limits=np.ascontiguousarray(limits,np.float64)
    textured=np.ascontiguousarray(textured,np.uint8);n=len(local)
    if local.shape!=(n,3,2) or limits.shape!=(n,) or textured.shape!=(n,):raise ValueError('Invalid CUDA geometry shape')
    l=library();status=np.zeros(n,np.int32);stats=np.zeros((n,2),np.int32);result=V();count=ct.c_int64()
    check(l,l.m2g_cuda_geometry(ptr(local),ptr(limits),ptr(textured),n,
          settings.max_leaf_area_ratio*settings.scene_scale_squared,settings.scene_scale_squared,
          settings.geometry_weight,settings.texture_weight,settings.split_threshold,settings.min_child_fraction,
          ct.byref(result),ct.byref(count),ptr(status),ptr(stats)))
    try:
        if count.value:
            raw=(ct.c_uint8*(count.value*LEAF_DTYPE.itemsize)).from_address(result.value)
            leaves=np.frombuffer(raw,dtype=LEAF_DTYPE).copy()
        else:leaves=np.empty(0,LEAF_DTYPE)
    finally:
        if result.value:l.m2g_cuda_free(result)
    leaves=leaves[status[leaves['root']]==0]
    leaves=leaves[np.lexsort((leaves['key'],leaves['root']))]
    return leaves,status,stats

def cuda_colors(leaves,mappings,texture):
    leaves=np.ascontiguousarray(leaves,dtype=LEAF_DTYPE)
    mappings=np.ascontiguousarray(mappings,np.float64)
    texture=np.ascontiguousarray(texture,np.float32)
    if mappings.shape!=(len(leaves),6) or texture.ndim!=3 or texture.shape[-1]!=3:raise ValueError('Invalid CUDA color input')
    out=np.empty((len(leaves),3),np.float64);l=library()
    check(l,l.m2g_cuda_colors(ptr(leaves),ptr(mappings),len(leaves),ptr(texture),texture.shape[0],texture.shape[1],ptr(QUAD_WEIGHT),ptr(out)))
    return out

def cuda_direct_colors(uv,texture):
    uv=np.ascontiguousarray(uv,np.float64);texture=np.ascontiguousarray(texture,np.float32)
    if uv.shape!=(len(uv),3,2) or texture.ndim!=3 or texture.shape[-1]!=3:
        raise ValueError('Invalid CUDA direct-color data')
    out=np.empty((len(uv),3),np.float64);l=library()
    check(l,l.m2g_cuda_direct_colors(ptr(uv),len(uv),ptr(texture),texture.shape[0],texture.shape[1],ptr(QUAD_WEIGHT),ptr(out)))
    return out

@dataclass
class LeafArrays:
    centers:np.ndarray
    covariance:np.ndarray
    colors:np.ndarray
    area:np.ndarray
    error:np.ndarray
    def __len__(self):return len(self.area)

class CudaGeometry:
    def __init__(self,tri,groups,images,refs,extent_refs,settings,face_ratio,face_mode,seed,uv,*,color_enabled,query_enabled=False,frame_cache=None):
        from .texture_partition_initialization import keep_face_mask,CHUNK
        tick=time.perf_counter();roots=[];ids=[];limits=[];textured=[]
        # Collect independent extent-forced faces across materials before any texture queries.
        for g,im,gi in zip(groups,images,range(len(groups)),strict=True):
            lo,hi=g['faces'];ref=extent_refs[gi] if extent_refs is not None else settings.scene_scale_squared
            cap=settings.max_leaf_area_ratio*ref
            for first in range(lo,hi,CHUNK):
                last=min(hi,first+CHUNK)
                local,_,_,a,_,cov=(frame_cache.get(first,last) if frame_cache is not None else triangle_frames(tri[first:last]))
                face=np.arange(first,last,dtype=np.int32)
                k=extent_area(cov)>cap
                if refs is not None:k&=keep_face_mask(a,refs[gi],face_ratio,face_ids=face,mode=face_mode,seed=seed)
                if k.any():
                    roots.append(local[k]);ids.append(face[k]);limits.append(np.full(k.sum(),cap))
                    textured.append(np.full(k.sum(),im is not None,np.uint8))
        self.prepass_seconds=time.perf_counter()-tick
        self.ids=np.concatenate(ids) if ids else np.empty(0,np.int32)
        self.local=np.concatenate(roots) if roots else np.empty((0,3,2),np.float64)
        self.uv=uv[self.ids];self.map=np.full(len(tri),-1,np.int32);self.map[self.ids]=np.arange(len(self.ids),dtype=np.int32)
        self.textured=np.concatenate(textured) if textured else np.empty(0,np.uint8)
        self.limits=np.concatenate(limits) if limits else np.empty(0,np.float64)
        tick=time.perf_counter();self.leaves,self.status,self.stats=geometry(self.local,self.limits,self.textured,settings)
        self.geometry_seconds=time.perf_counter()-tick
        self.offsets=np.r_[0,np.cumsum(np.bincount(self.leaves['root'],minlength=len(self.ids)))]
        self.colors=np.empty((len(self.leaves),3),np.float64)
        self.errors=np.empty(len(self.leaves),np.float64)
        self.certified=np.zeros(len(self.leaves),bool);self.group_prepared=np.zeros(len(self.ids),bool)
        self.color_enabled=color_enabled;self.color_seconds=0.;self.color_leaves=0
        self.query_enabled=query_enabled;self.query_ready=np.zeros(len(self.leaves),bool)
        self.query_seconds=0.;self.query_leaves=self.query_fallback_leaves=self.query_quadrature_leaves=0
        self.query_degenerate_leaves=0;self.query_failures=[]
        self.pyramid_build_seconds=0.;self.pyramid_builds=0
        self.bulk_seconds=0.;self.bulk_roots=0;self.bulk_leaves=0
        self.used_roots=self.used_leaves=self.fallback_roots=0
    def prepare_group(self,lo,hi,rgb,settings):
        a,b=np.searchsorted(self.ids,[lo,hi])
        if a==b:return
        start,end=self.offsets[[a,b]]
        if start==end:return
        leaf=self.leaves[start:end];m=leaf['moment'];cov=self._cov(m)
        tex=rgb is not None
        # Geometry and area checks remain mandatory on the CPU. Only certified texture
        # leaves use the same seven-point quadrature path as the frozen CPU implementation.
        upper=settings.error(m[:,0],cov,.25 if tex else 0.)
        self.errors[start:end]=upper
        cert=~settings.needs_split(m[:,0],upper,cov)
        self.certified[start:end]=cert
        self.group_prepared[a:b]=True
        if tex and self.color_enabled and cert.any():
            tick=time.perf_counter()
            l=leaf[cert];owners=l['root']
            local=self.local[owners];uv=self.uv[owners]
            J=np.swapaxes(uv[:,1:]-uv[:,:1],1,2)@np.linalg.inv(np.swapaxes(local[:,1:]-local[:,:1],1,2))
            off=uv[:,0]-np.einsum('nij,nj->ni',J,local[:,0])
            mappings=np.column_stack((J.reshape(-1,4),off))
            self.colors[start:end][cert]=cuda_colors(l,mappings,rgb)
            self.color_leaves+=int(cert.sum());self.color_seconds+=time.perf_counter()-tick
    def has_queries(self,lo,hi):
        if not self.query_enabled:return False
        a,b=np.searchsorted(self.ids,[lo,hi]);start,end=self.offsets[[a,b]]
        return bool(np.any(~self.certified[start:end]))
    def prepare_queries(self,lo,hi,pyramid,settings):
        from .texture_query_cuda import cached_pyramid,LazyCudaPyramid
        a,b=np.searchsorted(self.ids,[lo,hi]);start,end=self.offsets[[a,b]]
        ids=np.flatnonzero(~self.certified[start:end])+start
        if not len(ids):return
        tick=time.perf_counter()
        l=self.leaves[ids];owner=l['root'];local=self.local[owner];uv=self.uv[owner]
        J=np.swapaxes(uv[:,1:]-uv[:,:1],1,2)@np.linalg.inv(np.swapaxes(local[:,1:]-local[:,:1],1,2))
        off=uv[:,0]-np.einsum('nij,nj->ni',J,local[:,0])
        mappings=np.column_stack((J.reshape(-1,4),off))
        try:
            needs_build=isinstance(pyramid,LazyCudaPyramid) and pyramid.gpu is None
            device=cached_pyramid(pyramid)
            if needs_build:
                self.pyramid_builds+=1;self.pyramid_build_seconds+=pyramid.device_build_seconds
            stats,modes=device.query(l,mappings)
        except RuntimeError as e:
            self.query_failures.append(str(e));self.query_fallback_leaves+=len(ids)
            self.query_seconds+=time.perf_counter()-tick;return
        ok=(modes>=0)&np.isfinite(stats).all(1)
        color=np.clip(stats[ok,:3],0,1)
        variance=np.clip((stats[ok,3]-np.einsum('ni,ni->n',color,color))/3.,0,.25)
        m=l['moment'][ok];err=settings.error(m[:,0],self._cov(m),variance)
        # Recheck thresholds on the original CPU query when rounding could change a decision.
        safe=np.abs(err-settings.split_threshold)>1e-10*settings.split_threshold
        ready=ids[ok][safe];mode=modes[ok][safe]
        self.colors[ready]=color[safe];self.errors[ready]=err[safe];self.query_ready[ready]=True
        self.query_leaves+=len(ready);self.query_fallback_leaves+=len(ids)-len(ready)
        self.query_quadrature_leaves+=int((mode==1).sum());self.query_degenerate_leaves+=int((mode==2).sum())
        with pyramid._lock:
            pyramid.queries+=int((mode<2).sum());pyramid.fallback_queries+=int((mode==1).sum())
        self.query_seconds+=time.perf_counter()-tick
    @staticmethod
    def _cov(m):
        cov=np.empty((len(m),2,2),np.float64);cov[:,0,0]=m[:,3];cov[:,0,1]=cov[:,1,0]=m[:,4];cov[:,1,1]=m[:,5]
        return cov
    def bulk_fit(self,faces,settings,textured,constant,root_areas):
        # Gather already solved independent roots in original face order. Any
        # incomplete or numerically questionable root uses the original fit path.
        tick=time.perf_counter()
        roots=self.map[faces];candidate=np.flatnonzero(roots>=0)
        if not len(candidate):return None
        roots=roots[candidate]
        good=(self.status[roots]==0)&self.group_prepared[roots]
        roots=roots[good];candidate=candidate[good]
        if not len(roots):return None
        start=self.offsets[roots];counts=self.offsets[roots+1]-start
        good=counts>0;roots=roots[good];candidate=candidate[good];start=start[good];counts=counts[good]
        if not len(roots):return None
        owners=np.repeat(np.arange(len(roots),dtype=np.int64),counts)
        dest=np.repeat(start,counts)+np.arange(len(owners))-np.repeat(np.cumsum(counts)-counts,counts)
        m=self.leaves['moment'][dest];cov=self._cov(m);err=self.errors[dest];cert=self.certified[dest]
        ready=self.query_ready[dest]
        complete=(cert&self.color_enabled)|ready if textured else cert
        valid=complete&~settings.needs_split(m[:,0],err,cov)
        bad=np.bincount(owners,weights=~valid,minlength=len(roots))>0
        area=np.bincount(owners,weights=m[:,0],minlength=len(roots))
        ar=root_areas[candidate]
        good=(~bad)&(np.abs(area-ar)<=1e-7*ar)
        if not good.any():return None
        keep=good[owners];rs=roots[good];ct=counts[good];ix=dest[keep];mom=m[keep]
        col=self.colors[ix] if textured else np.broadcast_to(constant,(len(ix),3))
        arr=LeafArrays(mom[:,1:3],cov[keep],col,mom[:,0],err[keep])
        n=len(rs);k=len(ix);split=k-n
        self.used_roots+=n;self.used_leaves+=k;self.bulk_roots+=n;self.bulk_leaves+=k
        self.bulk_seconds+=time.perf_counter()-tick
        return SimpleNamespace(indices=candidate[good],counts=ct,leaves=arr,roots=n,splits=split,
          region_evaluations=2*k-n,directions_tested=split,split_faces=int((ct>1).sum()),
          area_limit_splits=int(self.stats[rs,0].sum()),extent_only_splits=int(self.stats[rs,1].sum()),
          deferred_texture_regions=split if textured else 0,
          certified_leaf_quadrature_count=int(self.certified[ix].sum()) if textured else 0)
    def fit(self,face,settings,pyramid,constant,root_area):
        r=self.map[face]
        if r<0:return None
        if self.status[r] or not self.group_prepared[r]:
            self.fallback_roots+=1;return None
        start,end=self.offsets[r:r+2];leaf=self.leaves[start:end];m=leaf['moment'];n=len(leaf)
        if not n or abs(m[:,0].sum()-root_area)>1e-7*root_area:
            self.fallback_roots+=1;return None
        cov=self._cov(m);cert=self.certified[start:end];err=self.errors[start:end].copy()
        if np.any(settings.exceeds_area(m[:,0])) or np.any(settings.exceeds_extent(cov)):
            self.fallback_roots+=1;return None
        if pyramid is None:
            if not cert.all():self.fallback_roots+=1;return None
            colors=np.broadcast_to(constant,(n,3))
        else:
            colors=np.empty((n,3),np.float64)
            ready=self.query_ready[start:end]
            if ready.any():
                colors[ready]=self.colors[start:end][ready]
                if np.any(err[ready]>settings.split_threshold):
                    self.fallback_roots+=1;return None
            needs_cpu=~cert&~ready
            if needs_cpu.any() or (cert.any() and not self.color_enabled):
                J,offset=uv_mapping(self.local[r],self.uv[r])
            if cert.any():
                if self.color_enabled:colors[cert]=self.colors[start:end][cert]
                else:colors[cert]=pyramid.color_quadrature_batch([p['polygon'][:p['n']] for p in leaf[cert]],lambda q:q@J.T+offset)
            for k in np.flatnonzero(needs_cpu):
                p=leaf[k]['polygon'][:leaf[k]['n']];uv=p@J.T+offset
                st=pyramid.quadrature(p,lambda q:q@J.T+offset) if polygon_area(uv)<=1e-18 else pyramid.query(uv)
                c,var,_=decode_statistics(st,J);colors[k]=c
                err[k]=settings.error(m[k,0],cov[k],var)
                if err[k]>settings.split_threshold:
                    self.fallback_roots+=1;return None
        splits=n-1;self.used_roots+=1;self.used_leaves+=n
        part=SimpleNamespace(splits=splits,evaluations=2*n-1,directions_tested=splits,numerical_stops=0,
           area_limit_splits=int(self.stats[r,0]),area_only_splits=0,extent_limit_splits=splits,
           extent_only_splits=int(self.stats[r,1]),aspect_limit_splits=0,aspect_only_splits=0,
           deferred_texture_regions=splits if pyramid is not None else 0,certified_leaf_quadrature_count=int(cert.sum()) if pyramid is not None else 0,
           multi_cut_events=0)
        return part,LeafArrays(m[:,1:3],cov,colors,m[:,0],err)
    def report(self):
        return {'prepass_seconds':self.prepass_seconds,'frontier_seconds':self.geometry_seconds,'cuda_color_seconds':self.color_seconds,
                'candidate_roots':len(self.ids),'device_geometry_rejected_roots':int(np.count_nonzero(self.status)),
                'status_counts':{str(k):int(v) for k,v in zip(*np.unique(self.status,return_counts=True))},
                'used_roots':self.used_roots,'fallback_roots':self.fallback_roots,'used_leaves':self.used_leaves,'cuda_colored_leaves':self.color_leaves,
                'cuda_query_seconds':self.query_seconds,'cuda_queried_leaves':self.query_leaves,
                'cuda_query_cpu_fallback_leaves':self.query_fallback_leaves,'cuda_query_quadrature_leaves':self.query_quadrature_leaves,
                'cuda_query_degenerate_uv_leaves':self.query_degenerate_leaves,'cuda_query_failures':self.query_failures,
                'cuda_pyramid_builds':self.pyramid_builds,'cuda_pyramid_build_seconds':self.pyramid_build_seconds,
                'bulk_roots':self.bulk_roots,'bulk_leaves':self.bulk_leaves,'bulk_seconds':self.bulk_seconds}
