"""Resident CUDA waves for local-observation refinement."""
import ctypes as ct
import numpy as np
from .texture_cuda import LEAF_DTYPE, ptr
from .texture_query_cuda import cached_pyramid, library

COMPACT_DTYPE = np.dtype([
    ("root", "i4"), ("pad", "i4"), ("key", "u8"),
    ("moment", "f8", (6,)), ("rgb", "f8", (3,))
], align=True)
assert COMPACT_DTYPE.itemsize == 88

def resident_refine(initial, maps, base, basis, rho, vm, projection, display, pyramid, const, settings, stats,
                    progress=None):
    """Return sorted-ready compact leaves and exceptional subtrees.

    Each material/mip batch belongs to a single mesh object. All its anchors
    stay resident while the region frontiers are processed.
    """
    k = int(vm[0])
    if not np.all(vm == k):
        return np.empty(0, COMPACT_DTYPE), initial
    i = projection.index[k]
    a, b = projection.offsets[i:i+2]
    logs = np.log(projection.distance[a:b])
    anchors = np.ascontiguousarray(np.column_stack((projection.anchors[a:b], logs)), np.float64)
    edges = getattr(settings, "edges", None)
    if edges is not None:
        assert display is None
        maps = initial["polygon"][:, :3].reshape(len(initial), 6).copy()
        maps[:, 0] = edges
    roots = np.ascontiguousarray(np.column_stack((base, basis.reshape(-1, 6), rho, maps)), np.float64)
    params = np.array([projection.support[i], projection.focal*projection.detail,
                      settings.rmax, settings.rmin, settings.min_area, settings.min_uv,
                      settings.rms2, settings.radius_factor, settings.min_child, settings.aspect], np.float64)
    ints = np.array([settings.max_depth, int(np.all(logs == logs[0])), int(edges is not None)], np.int32)
    constant = np.ascontiguousarray(const, np.float64)
    disp = cached_pyramid(display) if display is not None else None
    lin = cached_pyramid(pyramid) if pyramid is not None else None
    lib = library()
    good, bad = ct.c_void_p(), ct.c_void_p()
    ngood, nbad = ct.c_int64(), ct.c_int64()
    counters = np.zeros(5, np.int64)
    radius = ct.c_double()
    callback = ct.CFUNCTYPE(None, ct.c_int64)(progress) if progress else None
    rc = lib.m2g_resident_refine_with_progress(
        disp.handle if disp else None, lin.handle if lin else None, ptr(initial), len(initial),
        ptr(roots), ptr(anchors), len(anchors), ptr(params), ptr(ints), ptr(constant),
        settings.max_wave, ct.byref(good), ct.byref(ngood), ct.byref(bad), ct.byref(nbad),
        ptr(counters), ct.byref(radius), callback)
    if rc:
        raise RuntimeError("CUDA resident refinement: " + lib.m2g_query_error().decode())
    def array(p,n,dtype):
        if not n:return np.empty(0,dtype)
        raw=(ct.c_ubyte*(n*dtype.itemsize)).from_address(p.value)
        return np.frombuffer(raw,dtype=dtype).copy()
    try:
        out = array(good,ngood.value,COMPACT_DTYPE)
        exceptions = array(bad,nbad.value,LEAF_DTYPE)
    finally:
        if good:lib.m2g_resident_free(good)
        if bad:lib.m2g_resident_free(bad)
    for name,count in zip(("waves","geometry_splits","texture_splits","texture_queries","depth_stops"),counters,strict=True):
        stats[name] += int(count)
    stats["max_leaf_radius_pixels"]=max(stats["max_leaf_radius_pixels"],radius.value)
    stats["resident_exception_leaves"]=stats.get("resident_exception_leaves",0)+len(exceptions)
    return out, exceptions

from .texture_query_cuda import CudaPyramid, LazyCudaPyramid
from .local_cuda import LazyDisplayPyramid
from .texture_pyramid import QUAD_WEIGHT
import time

class ColorPyramid(CudaPyramid):
    @classmethod
    def from_rgb(cls,rgb,boundary_level=0):
        self=cls.__new__(cls);self.handle=None;self.lib=library();self.scratch_bytes=0
        rgb=np.ascontiguousarray(rgb,np.float32)
        self.handle=self.lib.m2g_query_create_color_rgb(ptr(rgb),rgb.shape[0],rgb.shape[1],ptr(QUAD_WEIGHT))
        if not self.handle:
            raise RuntimeError("CUDA RGB cache: "+self.lib.m2g_query_error().decode())
        return self

    def direct(self,uv):
        uv=np.ascontiguousarray(uv,np.float64)
        if uv.shape!=(len(uv),3,2):raise ValueError("Invalid direct UV shape")
        n=len(uv);out=np.empty((n,3),np.float64)
        self.scratch_bytes=max(self.scratch_bytes,n*(6+3)*8)
        if self.lib.m2g_query_direct_colors(self.handle,ptr(uv),n,ptr(out)):
            raise RuntimeError("CUDA resident direct RGB: "+self.lib.m2g_query_error().decode())
        return out

class LazyColorPyramid(LazyCudaPyramid):
    def device(self):
        if self.gpu is None:
            t=time.perf_counter()
            self.gpu=ColorPyramid.from_rgb(self.rgb)
            self.device_build_seconds+=time.perf_counter()-t
        return self.gpu

    @property
    def nbytes(self):
        return 0 if self.gpu is None else self.rgb.shape[0]*self.rgb.shape[1]*7*4+self.gpu.scratch_bytes

class ResidentDisplayPyramid(LazyDisplayPyramid):
    def _cpu(self):
        # CUDA and CPU construct identical float32 statistic levels. Download
        # existing levels instead of reconstructing the entire texture for a
        # handful of reference queries; preserve the Python/native query itself.
        if self.cpu is None and self.gpu is not None:
            from .local_partition import FastDisplayPyramid
            t=time.perf_counter()
            h,w=self.rgb.shape[:2];levels=[];i=0
            while True:
                levels.append(self.gpu.copy_level(i,(h,w,7)))
                if h==w==1:break
                h=(h+1)//2;w=(w+1)//2;i+=1
            self.cpu=FastDisplayPyramid.from_levels(levels,self.boundary_level,self.native)
            self.cpu_build_seconds+=time.perf_counter()-t
        return super()._cpu()


def exact_cut_batch(leaves,maps,stats,texture):
    """Batch the reference fallback without changing the LAPACK tie break.

    Keep the small dot products and texture tensor expressions in their
    original NumPy form. Only call the existing clip and moment arithmetic
    in bulk, with the same 1e-7 area tolerance and 5% child-area guard.
    """
    from .local_cpu import geometry_library
    from .texture_cuda import CudaGeometry
    from .texture_partition import tangent_aspect_ratio,decode_statistics
    n=len(leaves)
    cov=CudaGeometry._cov(leaves["moment"])
    val,vec=np.linalg.eigh(cov)
    major=vec[:,:,1].copy()
    chosen=major.copy()
    candidate=texture&(tangent_aspect_ratio(cov)<=4.)
    for i in np.flatnonzero(candidate):
        _,_,S=decode_statistics(stats[i],maps[i,:4].reshape(2,2))
        w=np.maximum(val[i],0)*np.maximum(np.diag(vec[i].T@S@vec[i]),0)
        chosen[i]=vec[i,:,int(np.argmax(w))]
    # match the exact signed direction and per-polygon projection operation.
    lib=geometry_library()
    def cut(p,d):
        p=np.ascontiguousarray(p,LEAF_DTYPE)
        d=np.ascontiguousarray(d,np.float64).copy()
        k=np.argmax(np.abs(d),axis=1)
        d*=np.where(d[np.arange(len(d)),k]>=0,1.,-1.)[:,None]
        mid=np.empty(len(d),np.float64)
        for i in range(len(d)):
            v=p[i]["polygon"][:p[i]["n"]]@d[i]
            mid[i]=(v.min()+v.max())*.5
        out=np.zeros((len(p),2),LEAF_DTYPE)
        ok=np.zeros(len(p),np.uint8)
        if lib.m2g_reference_cut_batch(ptr(p),ptr(d),ptr(mid),len(p),ptr(out),ptr(ok)):
            raise RuntimeError("CPU batched exact cut")
        return out,ok.astype(bool)
    out,ok=cut(leaves,chosen)
    # The scalar reference retries the major axis for non-major candidates
    # whose children violate the same covariance aspect ratio.
    retry=~ok
    minor=np.array([abs(x@y)<.99999 for x,y in zip(chosen,major,strict=True)])
    test=np.flatnonzero(ok&minor)
    if len(test):
        child_cov=CudaGeometry._cov(out[test]["moment"].reshape(-1,6))
        retry[test]=tangent_aspect_ratio(child_cov).reshape(-1,2).max(1)>4.
    if retry.any():
        out[retry],ok[retry]=cut(leaves[retry],major[retry])
    return out,ok
