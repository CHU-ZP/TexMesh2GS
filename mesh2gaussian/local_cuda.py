"""Batched CUDA local refinement; numerical exceptions use the original CPU tree."""
from dataclasses import dataclass
from types import SimpleNamespace
import time
import numpy as np
from .texture_cuda import LEAF_DTYPE,LeafArrays,CudaGeometry,library,ptr,check,cuda_colors
from .texture_query_cuda import cached_pyramid,LazyCudaPyramid
from .texture_partition import extent_area
from .local_partition import DisplayCache,FastDisplayPyramid
from .color import linear_to_srgb

class LazyDisplayPyramid(LazyCudaPyramid):
    def _cpu(self):
        if self.cpu is None:
            t=time.perf_counter()
            self.cpu=FastDisplayPyramid(self.rgb,self.boundary_level,native=self.native)
            self.cpu_build_seconds+=time.perf_counter()-t
        return self.cpu

class CudaDisplayCache(DisplayCache):
    def get(self,image,linear_rgb):
        k=image.as_pointer()
        if k in self.items:p=self.items.pop(k)
        else:
            p=LazyDisplayPyramid(linear_to_srgb(linear_rgb).astype(np.float32),self.boundary_level,self.native)
            self.builds+=1
        self.items[k]=p
        # Include the retained RGB buffer in the cache budget.
        while len(self.items)>1 and sum(x.nbytes+x.rgb.nbytes for x in self.items.values())>self.max_bytes:
            self.items.popitem(last=False)
        return p

def mapping(local,uv):
    J=np.swapaxes(uv[:,1:]-uv[:,:1],1,2)@np.linalg.inv(np.swapaxes(local[:,1:]-local[:,:1],1,2))
    off=uv[:,0]-np.einsum('nij,nj->ni',J,local[:,0])
    return np.column_stack((J.reshape(-1,4),off))

def root_leaves(local,a,c,cov):
    n=len(local);p=np.zeros(n,LEAF_DTYPE);p['root']=np.arange(n,dtype=np.int32);p['n']=3
    p['polygon'][:,:3]=local
    p['moment']=np.column_stack((a,c,cov[:,0,0],cov[:,0,1],cov[:,1,1]))
    return p

def variance(st):
    c=np.clip(st[:,:3],0,1)
    return c,np.clip((st[:,3]-np.einsum('ni,ni->n',c,c))/3.,0,.25)

def exact_region_stats(pyramid,leaf,jm):
    from .texture_pyramid import polygon_area
    poly=leaf['polygon'][:leaf['n']]
    J=jm[:4].reshape(2,2);off=jm[4:]
    uv=poly@J.T+off
    if polygon_area(uv)<=1e-18:
        return pyramid.quadrature(poly,lambda q:q@J.T+off)
    return pyramid.query(uv)

def cuda_cut(leaves,mappings,stats,texture,settings):
    p=np.ascontiguousarray(leaves,dtype=LEAF_DTYPE);m=np.ascontiguousarray(mappings,np.float64)
    st=np.ascontiguousarray(stats,np.float64);mode=np.ascontiguousarray(texture,np.uint8)
    n=len(p);dst=np.empty(n*2,LEAF_DTYPE);code=np.zeros(n,np.int32);g=np.zeros(n,np.int32);d=np.zeros(n,np.int32)
    if n:
        l=library()
        check(l,l.m2g_cuda_local_split(ptr(p),ptr(m),ptr(st),ptr(mode),n,
            settings.min_child_fraction,settings.aspect_guard,ptr(dst),ptr(code),ptr(g),ptr(d)))
    return dst.reshape(n,2),code,g,d

@dataclass
class RefinedBatch:
    face_ids:np.ndarray
    counts:np.ndarray
    leaves:LeafArrays
    stats:dict
    failed:np.ndarray
    timing:dict
    def __post_init__(self):self.offsets=np.r_[0,np.cumsum(self.counts)]
    def fit(self,face):
        i=int(np.searchsorted(self.face_ids,face))
        if i==len(self.face_ids) or self.face_ids[i]!=face or self.failed[i]:return None
        l,r=self.offsets[i:i+2];n=int(r-l)
        if n<=0:return None
        a=self.leaves
        part=SimpleNamespace(**{k:int(v[i]) for k,v in self.stats.items()})
        return part,LeafArrays(a.centers[l:r],a.covariance[l:r],a.colors[l:r],a.area[l:r],a.error[l:r])
    def bulk_fit(self,face_ids):
        if not len(self.face_ids):return None
        rows=np.searchsorted(self.face_ids,face_ids)
        safe=np.minimum(rows,len(self.face_ids)-1)
        valid=(rows<len(self.face_ids))&(self.face_ids[safe]==face_ids)&~self.failed[safe]
        ix=np.flatnonzero(valid);rows=rows[ix]
        if not len(ix):return None
        counts=self.counts[rows];start=self.offsets[rows]
        dest=np.repeat(start,counts)+np.arange(int(counts.sum()))-np.repeat(np.cumsum(counts)-counts,counts)
        a=self.leaves
        leaf=LeafArrays(a.centers[dest],a.covariance[dest],a.colors[dest],a.area[dest],a.error[dest])
        part=SimpleNamespace(**{k:int(v[rows].sum()) for k,v in self.stats.items()})
        return SimpleNamespace(indices=ix,counts=counts,leaves=leaf,part=part)

def refine(face_ids,initial,local,uv,rgb,pyramid,display,settings,root_area,initial_stats=None):
    """GPU splits, texture queries and colors; no per-region Python recursion.

    Root IDs in initial are dense indices into face_ids. If any region has an
    ambiguous numerical decision, discard that root and recompute it on CPU.
    """
    t0=time.perf_counter();n=len(face_ids)
    maps=mapping(local,uv);failed=np.zeros(n,bool)
    sc={k:np.zeros(n,np.int64) for k in (
        'local_texture_splits','local_only_splits','guard_fallbacks','area_limit_splits','area_only_splits',
        'extent_limit_splits','extent_only_splits','aspect_limit_splits','aspect_only_splits',
        'deferred_texture_regions','certified_leaf_quadrature_count','multi_cut_events','numerical_stops','directions_tested')}
    ni=np.bincount(initial['root'],minlength=n)
    sc['extent_limit_splits'][:]=ni-1;sc['directions_tested'][:]=ni-1;sc['deferred_texture_regions'][:]=ni-1
    if initial_stats is not None:sc['area_limit_splits'][:]=initial_stats[:,0];sc['extent_only_splits'][:]=initial_stats[:,1]
    timing=dict(waves=0,display_queries=0,linear_queries=0,split_parents=0,valid_split_parents=0,
                display_seconds=0.,linear_seconds=0.,cut_seconds=0.,color_seconds=0.,cpu_query_seconds=0.,cpu_display_queries=0,cpu_linear_queries=0,status_counts={})
    p=initial;leaves=[];colors=[];errors=[];certified=[]
    threshold=settings.local_texture_rms**2;floor=settings.local_texture_min_extent_ratio*settings.extent_reference_squared
    cap=settings.max_leaf_area_ratio*settings.extent_reference_squared;area_cap=settings.max_leaf_area_ratio*settings.scene_scale_squared
    def add(k,root,mask=True):
        sc[k]+=np.bincount(root,weights=None if mask is True else np.asarray(mask,np.int64),minlength=n).astype(np.int64)
    def query(pyr,ps):
        return cached_pyramid(pyr).query(ps,maps[ps['root']])
    while len(p):
        p=p[~failed[p['root']]]
        if not len(p):break
        timing['waves']+=1
        m=p['moment'];root=p['root'];cov=CudaGeometry._cov(m);ext=extent_area(cov);a=m[:,0]
        near=(np.abs(ext-cap)<=cap*1e-11)|(np.abs(a-floor)<=floor*1e-11)|(np.abs(ext-floor)<=floor*1e-11)
        failed[root[near]]=True
        forced=ext>cap;area_ex=a>area_cap
        active=(ext>floor)&(a>floor)&~forced&~failed[root]
        st=np.zeros((len(p),7),np.float64);local_ex=np.zeros(len(p),bool)
        if active.any():
            ix=np.flatnonzero(active);ts=time.perf_counter()
            q,mode=query(display,p[ix]);timing['display_seconds']+=time.perf_counter()-ts;timing['display_queries']+=len(ix)
            _,var=variance(q)
            # A very near tie can change when replaying the original geometry
            # tree, even with exact CPU texture statistics on the GPU polygon.
            # Recompute that entire source triangle to preserve strict topology.
            near_tie=np.abs(var-threshold)<=2e-8
            failed[root[ix[near_tie]]]=True
            bad=((mode<0)|~np.isfinite(q).all(1)|(np.abs(var-threshold)<=1e-7))&~failed[root[ix]]
            if bad.any():
                ts=time.perf_counter()
                for j in np.flatnonzero(bad):
                    q[j]=exact_region_stats(display,p[ix[j]],maps[root[ix[j]]])
                timing['cpu_query_seconds']+=time.perf_counter()-ts
                timing['cpu_display_queries']+=int(bad.sum())
                _,var=variance(q)
                failed[root[ix[np.abs(var-threshold)<=2e-8]]]=True
            failed[root[ix[~np.isfinite(q).all(1)]]]=True
            st[ix]=q;local_ex[ix]=var>threshold
        upper=settings.error(a,cov,.25);cert=~settings.needs_split(a,upper,cov)
        err=upper.copy();col=np.empty((len(p),3),np.float64)
        need=~cert&~forced&~failed[root]
        if need.any():
            ix=np.flatnonzero(need);ts=time.perf_counter()
            q,mode=query(pyramid,p[ix]);timing['linear_seconds']+=time.perf_counter()-ts;timing['linear_queries']+=len(ix)
            color,var=variance(q);e=settings.error(a[ix],cov[ix],var)
            bad=(mode<0)|~np.isfinite(q).all(1)|(np.abs(e-settings.split_threshold)<=1e-10*settings.split_threshold)
            if bad.any():
                ts=time.perf_counter()
                for j in np.flatnonzero(bad):
                    q[j]=exact_region_stats(pyramid,p[ix[j]],maps[root[ix[j]]])
                timing['cpu_query_seconds']+=time.perf_counter()-ts
                timing['cpu_linear_queries']+=int(bad.sum())
                color,var=variance(q);e=settings.error(a[ix],cov[ix],var)
            failed[root[ix[~np.isfinite(q).all(1)]]]=True
            err[ix]=e;col[ix]=color
        legacy=err>settings.split_threshold
        # An exceptional legacy candidate search is still evaluated by the
        # unchanged CPU reference. Local-driven and forced cuts stay on CUDA.
        failed[root[legacy&~local_ex&~forced]]=True
        valid=~failed[root]
        split=valid&(forced|local_ex|area_ex)
        done=valid&~split
        if done.any():
            ix=np.flatnonzero(done);q=ix[cert[ix]]
            if len(q):add('certified_leaf_quadrature_count',root[q])
            # Delay certified colors until all waves finish, so a failed root
            # never incurs an unnecessary color query or texture upload.
            leaves.append(p[ix]);colors.append(col[ix]);errors.append(err[ix]);certified.append(cert[ix])
        ix=np.flatnonzero(split)
        if not len(ix):break
        rr=root[ix];is_texture=local_ex[ix]&~forced[ix]
        ts=time.perf_counter()
        children,code,g,dirs=cuda_cut(p[ix],maps[rr],st[ix],is_texture,settings)
        timing['cut_seconds']+=time.perf_counter()-ts;timing['split_parents']+=len(ix)
        for k,v in zip(*np.unique(code,return_counts=True)):timing['status_counts'][str(k)]=timing['status_counts'].get(str(k),0)+int(v)
        failed[rr[code!=0]]=True
        ok=(code==0)&~failed[rr];timing['valid_split_parents']+=int(ok.sum())
        ii=ix[ok];roots=rr[ok];tex=is_texture[ok]
        add('local_texture_splits',roots,tex);add('local_only_splits',roots,tex&~legacy[ii]&~area_ex[ii])
        add('guard_fallbacks',roots,g[ok]);add('directions_tested',roots,dirs[ok])
        add('area_limit_splits',roots,area_ex[ii]);add('area_only_splits',roots,area_ex[ii]&~legacy[ii]&~forced[ii]&~tex)
        add('extent_limit_splits',roots,forced[ii]);add('extent_only_splits',roots,forced[ii]&~area_ex[ii]&~legacy[ii])
        # Deferred-region counters are conservative diagnostic counts.
        add('deferred_texture_regions',roots,forced[ii])
        p=children[ok].reshape(-1)
    if leaves:
        p=np.concatenate(leaves);c=np.concatenate(colors);e=np.concatenate(errors);cert=np.concatenate(certified)
        area_sum=np.bincount(p['root'],weights=p['moment'][:,0],minlength=n)
        failed|=(np.abs(area_sum-root_area)>1e-7*root_area)
        keep=~failed[p['root']];p=p[keep];c=c[keep];e=e[keep];cert=cert[keep]
        if cert.any():
            ts=time.perf_counter();q=p[cert];jm=maps[q['root']]
            if isinstance(pyramid,LazyCudaPyramid) and pyramid.gpu is None:
                c[cert]=cuda_colors(q,jm,rgb)
            else:c[cert]=cached_pyramid(pyramid).colors(q,jm)
            timing['color_seconds']+=time.perf_counter()-ts
        order=np.lexsort((p['key'],p['root']));p=p[order];c=c[order];e=e[order]
    else:
        p=np.empty(0,LEAF_DTYPE);c=np.empty((0,3));e=np.empty(0);failed[:]=True
    counts=np.bincount(p['root'],minlength=n);failed|=counts==0
    sc['splits']=np.maximum(counts-1,0);sc['evaluations']=np.maximum(2*counts-1,0)
    m=p['moment'];arr=LeafArrays(m[:,1:3].copy(),CudaGeometry._cov(m),c,m[:,0].copy(),e)
    timing.update(total_seconds=time.perf_counter()-t0,roots=n,solved_roots=int((~failed).sum()),fallback_roots=int(failed.sum()),leaves=len(p))
    return RefinedBatch(face_ids,counts,arr,sc,failed,timing)

def geometry_refine(gpu,blocked,rgb,pyramid,display,settings,tri):
    start=gpu.offsets[blocked];counts=gpu.offsets[blocked+1]-start
    own=np.repeat(np.arange(len(blocked),dtype=np.int32),counts)
    ix=np.repeat(start,counts)+np.arange(len(own))-np.repeat(np.cumsum(counts)-counts,counts)
    p=gpu.leaves[ix].copy();p['root']=own
    t=tri[gpu.ids[blocked]]
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
    return refine(gpu.ids[blocked],p,gpu.local[blocked],gpu.uv[blocked],rgb,pyramid,display,settings,area,gpu.stats[blocked])
