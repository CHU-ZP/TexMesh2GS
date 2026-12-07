"""An independent display-RGB texture error, bounded by mixed geometric extent."""
from collections import OrderedDict
from dataclasses import dataclass,replace
import math
import numpy as np
from .texture_partition import (PartitionSettings,TrianglePartition,Region,decode_statistics,extent_area)
from .texture_pyramid import TexturePyramid,polygon_area,linear_lookup,QUAD_BARY,QUAD_WEIGHT
from .color import linear_to_srgb

@dataclass(frozen=True)
class LocalSettings(PartitionSettings):
    local_texture_rms: float=.01568627450980392
    local_texture_min_extent_ratio: float=3e-6
    def __post_init__(self):
        super().__post_init__()
        if not (np.isfinite(self.local_texture_rms) and 0<self.local_texture_rms<=.5):
            raise ValueError("local_texture_rms must be in (0,.5]")
        if not (np.isfinite(self.local_texture_min_extent_ratio) and self.local_texture_min_extent_ratio>0):
            raise ValueError("local texture minimum extent ratio must be positive")
    def local_active(self,cov,area):
        limit=self.local_texture_min_extent_ratio*self.extent_reference_squared
        return (extent_area(cov)>limit) & (np.asarray(area)>limit)

class FastDisplayPyramid(TexturePyramid):
    def query(self,uv_poly):
        p=np.asarray(uv_poly,np.float64)
        lo=p.min(0);hi=p.max(0);span=(hi-lo)*[self.width,self.height]
        tile=np.floor(lo);top=np.ceil(hi)
        # All other cases use exactly the legacy implementation.
        if (top-tile==1).all() and np.isfinite(lo).all() and max(abs(tile).max(),abs(top).max())<=2**52 and (self.boundary_level==0 or span.max()>4):
            q=p-tile
            if self.native_tile is not None and (self.boundary_level==0 or span.max()<16):
                uv=np.column_stack((q[:,0]*self.width,(1-q[:,1])*self.height))
                stat,mass=self.native_tile(uv)
            else:stat,mass=self._scanline_tile(q)
            if mass>0:
                with self._lock:self.queries+=1
                return stat/mass
        return super().query(p)


class DisplayCache:
    """Bounded second pyramid, storing display-space moments and gradients only."""
    def __init__(self,boundary_level=3,native=True,max_bytes=512*1024**2):
        self.items=OrderedDict();self.boundary_level=boundary_level;self.native=native
        self.max_bytes=max_bytes;self.builds=0
    def get(self,image,linear_rgb):
        k=image.as_pointer()
        if k in self.items:p=self.items.pop(k)
        else:
            p=FastDisplayPyramid(linear_to_srgb(linear_rgb).astype(np.float32),boundary_level=self.boundary_level,native=self.native)
            self.builds+=1
        self.items[k]=p
        while len(self.items)>1 and sum(x.nbytes for x in self.items.values())>self.max_bytes:
            self.items.popitem(last=False)
        return p

def small_root_variances(display,uv):
    """Exactly batch the existing seven-tap fallback for small UV root triangles."""
    q=np.einsum("ki,nij->nkj",QUAD_BARY,uv).reshape(-1,2)
    v=linear_lookup(display.levels[0],q).reshape(len(uv),len(QUAD_WEIGHT),7)
    m=np.einsum("k,nkc->nc",QUAD_WEIGHT,v)
    return np.clip((m[:,3]-np.sum(np.clip(m[:,:3],0,1)**2,axis=1))/3,0,.25)

class LocalPartition(TrianglePartition):
    def __init__(self,*args,display=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.display=display;self.local_texture_splits=0;self.local_only_splits=0
        self.local_floor_leaves=0;self.local_tested_leaves=0;self.local_max_active_leaf_variance=0.
        if (self.pyramid is None)!=(display is None):raise ValueError("both texture pyramids are required")
    def display_stats(self,r):
        if getattr(r,"display_variance",None) is not None:return
        uv=r.polygon@self.J.T+self.offset
        if polygon_area(uv)<=1e-18:
            stat=self.display.quadrature(r.polygon,lambda q:q@self.J.T+self.offset)
        else:stat=self.display.query(uv)
        _,r.display_variance,r.display_structure=decode_statistics(stat,self.J)
    def prepare_legacy(self,r):
        if r.error is not None:return r
        if self.settings.certified_leaf_quadrature and self.pyramid is not None:
            upper=float(self.settings.error(r.area,r.covariance,.25))
            if not self.settings.needs_split(r.area,upper,r.covariance):
                r.error=upper;r.quadrature_leaf=True;return r
        return self.materialize(r)
    def display_candidate(self,p):
        # Score candidate lines with display statistics. The original linear
        # color/error is evaluated only on the chosen children when necessary.
        self.evaluations+=1
        a,center,cov=self._moments(p)
        r=Region(p,a,center,cov,None,None,None,None)
        self.display_stats(r)
        return r
    def split_display(self,parent):
        # A local texture split only needs the parent texture tensor. Use the
        # midpoint along the dominant direction; re-evaluate actual child errors
        # when popped. Geometry/legacy split logic is unchanged.
        proxy=replace(parent,structure=parent.display_structure)
        limit=self.settings.min_child_fraction*parent.area
        for direction in self.directions(proxy):
            self.directions_tested+=1
            if direction[np.argmax(np.abs(direction))]<0:direction=-direction
            projection=parent.polygon@direction
            low,high=projection.min(),projection.max()
            if high<=low:continue
            cut=(low+high)*.5
            p1=self._clip(parent.polygon,direction,cut)
            p2=self._clip(parent.polygon,-direction,-cut)
            if min(self._area(p1),self._area(p2))<limit:continue
            children=[]
            for p in (p1,p2):
                self.evaluations+=1
                a,c,cov=self._moments(p)
                children.append(Region(p,a,c,cov,None,None,None,None))
            return tuple(children)
        return None
    def run(self):
        root=self.region(self.local,defer_forced=True)
        stack=[root];leaves=[]
        while stack:
            r=stack.pop()
            area_exceeded=bool(self.settings.exceeds_area(r.area))
            extent_exceeded=bool(self.settings.exceeds_extent(r.covariance))
            aspect_exceeded=bool(self.settings.exceeds_aspect(r.covariance))
            forced=extent_exceeded or aspect_exceeded
            if not forced:self.prepare_legacy(r)
            legacy_exceeded=(r.error if r.error is not None else self.settings.error(r.area,r.covariance,.25))>self.settings.split_threshold
            active=self.display is not None and bool(self.settings.local_active(r.covariance,r.area))
            local=False
            if active and not forced:
                self.display_stats(r)
                local=r.display_variance>self.settings.local_texture_rms**2
            if not (area_exceeded or legacy_exceeded or forced or local):
                if self.display is not None:
                    if active:
                        self.local_tested_leaves+=1
                        self.local_max_active_leaf_variance=max(self.local_max_active_leaf_variance,r.display_variance)
                    else:self.local_floor_leaves+=1
                leaves.append(r);continue
            if forced:
                children=self.split_multi(r) if self.settings.geometry_multi_cut and extent_exceeded else self.split_area_only(r)
            elif local:
                children=self.split_display(r)
            elif not legacy_exceeded:children=self.split_area_only(r)
            else:children=self.split(r)
            if children is None:
                self.numerical_stops+=1;leaves.append(self.prepare_legacy(r));continue
            n=len(children)-1;self.splits+=n
            self.area_limit_splits+=n*int(area_exceeded)
            self.area_only_splits+=n*int(area_exceeded and not legacy_exceeded and not forced and not local)
            self.extent_limit_splits+=n*int(extent_exceeded)
            self.extent_only_splits+=n*int(extent_exceeded and not aspect_exceeded and not area_exceeded and not legacy_exceeded)
            self.aspect_limit_splits+=n*int(aspect_exceeded)
            self.aspect_only_splits+=n*int(aspect_exceeded and not extent_exceeded and not area_exceeded and not legacy_exceeded)
            self.local_texture_splits+=n*int(local and not forced)
            self.local_only_splits+=n*int(local and not forced and not legacy_exceeded and not area_exceeded)
            stack.extend(children[::-1])
        if abs(sum(r.area for r in leaves)-root.area)>1e-7*root.area:
            raise ArithmeticError("partition did not preserve triangle area")
        certified=[r for r in leaves if r.quadrature_leaf]
        if certified:
            rgb=self.pyramid.color_quadrature_batch([r.polygon for r in certified],lambda q:q@self.J.T+self.offset)
            for r,col in zip(certified,rgb,strict=True):r.color=col
            self.certified_leaf_quadrature_count=len(certified)
        return leaves
