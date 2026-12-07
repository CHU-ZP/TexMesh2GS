"""Threshold-driven convex partitions of a single textured triangle, no fitting loop."""
from dataclasses import dataclass
import math
import numpy as np

from .texture_pyramid import clip_halfplane, polygon_area

DEFAULT_SPLIT_THRESHOLD=1e-5
DEFAULT_SIGMA_MULTIPLIER=.65*math.sqrt(12.)


def extent_area(covariance):
    """Squared side of the equivalent square along the maximum covariance axis."""
    c=np.asarray(covariance)
    a,b,d=c[...,0,0],c[...,0,1],c[...,1,1]
    return 6.*(a+d+np.hypot(a-d,2.*b))


def tangent_aspect_ratio(covariance):
    """Aspect ratio with the same eigenvalue floor as the Gaussian packer."""
    v=np.linalg.eigvalsh(covariance)
    major=np.maximum(v[...,1],np.finfo(np.float64).tiny)
    minor=np.maximum(v[...,0],major*1e-16)
    return np.sqrt(major/minor)


@dataclass(frozen=True)
class PartitionSettings:
    scene_scale_squared: float
    split_threshold: float=DEFAULT_SPLIT_THRESHOLD
    geometry_weight: float=1.
    texture_weight: float=1.
    min_child_fraction: float=.05
    secondary_tensor_ratio: float=.15
    max_leaf_area_ratio: float|None=None
    extent_aware_area_limit: bool=False
    extent_scale_squared: float|None=None
    max_leaf_aspect_ratio: float|None=None
    aspect_min_extent_ratio: float|None=None
    defer_forced_texture: bool=False
    native_geometry: bool=False
    certified_leaf_quadrature: bool=False
    geometry_multi_cut: bool=False

    def __post_init__(self):
        if not (np.isfinite(self.scene_scale_squared) and self.scene_scale_squared>0):
            raise ValueError('Scene scale must be positive and finite')
        if not (np.isfinite(self.split_threshold) and self.split_threshold>0):
            raise ValueError('Split threshold must be positive and finite')
        if not (np.isfinite([self.geometry_weight,self.texture_weight]).all()
                and self.geometry_weight>=0 and self.texture_weight>=0
                and self.geometry_weight+self.texture_weight>0):
            raise ValueError('Nonnegative finite error weights required')
        if not (0<self.min_child_fraction<.5 and 0<=self.secondary_tensor_ratio<=1):
            raise ValueError('Invalid split geometry/tensor settings')
        if self.max_leaf_area_ratio is not None and not (
                np.isfinite(self.max_leaf_area_ratio) and self.max_leaf_area_ratio>0):
            raise ValueError('Maximum leaf area ratio must be positive and finite')
        if self.extent_aware_area_limit and self.max_leaf_area_ratio is None:
            raise ValueError('Extent-aware area limit requires max_leaf_area_ratio')
        if self.extent_scale_squared is not None and not (
                np.isfinite(self.extent_scale_squared) and self.extent_scale_squared>0):
            raise ValueError('Extent reference squared diagonal must be positive and finite')
        if self.max_leaf_aspect_ratio is not None:
            if not (np.isfinite(self.max_leaf_aspect_ratio) and self.max_leaf_aspect_ratio>1):
                raise ValueError('Maximum aspect ratio must be finite and greater than one')
            if self.aspect_min_extent_ratio is None or not (
                    np.isfinite(self.aspect_min_extent_ratio) and self.aspect_min_extent_ratio>0):
                raise ValueError('Aspect splitting requires a positive minimum extent ratio')

    @property
    def extent_reference_squared(self):
        return self.scene_scale_squared if self.extent_scale_squared is None else self.extent_scale_squared

    def error(self,area,covariance,variance):
        s=self.scene_scale_squared
        return (area/s)*(self.geometry_weight*np.trace(covariance,axis1=-2,axis2=-1)/s
                         +self.texture_weight*variance)

    def exceeds_area(self,area):
        if self.max_leaf_area_ratio is None:
            return np.zeros_like(area,dtype=bool)
        return np.asarray(area)>self.max_leaf_area_ratio*self.scene_scale_squared

    def exceeds_extent(self,covariance):
        if not self.extent_aware_area_limit:
            return False
        if covariance is None:
            raise ValueError('Covariance required for extent-aware area limit')
        return extent_area(covariance)>self.max_leaf_area_ratio*self.extent_reference_squared

    def exceeds_aspect(self,covariance):
        if self.max_leaf_aspect_ratio is None:
            return False
        if covariance is None:
            raise ValueError('Covariance required for aspect-aware splitting')
        return ((extent_area(covariance)>self.aspect_min_extent_ratio*self.scene_scale_squared)
                & (tangent_aspect_ratio(covariance)>self.max_leaf_aspect_ratio))

    def forced_geometry(self,covariance):
        return self.exceeds_extent(covariance)|self.exceeds_aspect(covariance)

    def needs_split(self,area,error,covariance=None):
        return ((np.asarray(error)>self.split_threshold)|self.exceeds_area(area)
                |self.forced_geometry(covariance))


@dataclass
class Region:
    polygon: np.ndarray
    area: float
    center: np.ndarray
    covariance: np.ndarray
    color: np.ndarray|None
    variance: float|None
    structure: np.ndarray|None
    error: float|None
    quadrature_leaf: bool=False


def polygon_moments(polygon):
    """Exact area, centroid and central covariance for a convex polygon."""
    p=np.asarray(polygon,np.float64)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3:
        raise ValueError('Polygon has fewer than three vertices')
    t=np.stack((np.repeat(p[:1],len(p)-2,axis=0),p[1:-1],p[2:]),axis=1)
    d=t[:,1:]-t[:,:1]
    a=np.abs(d[:,0,0]*d[:,1,1]-d[:,0,1]*d[:,1,0])*.5
    area=float(a.sum())
    if not math.isfinite(area) or area<=0:
        raise ValueError('Degenerate polygon')
    centers=t.mean(1);offset=t-centers[:,None]
    local_cov=np.einsum('nki,nkj->nij',offset,offset)/12
    mean=(a[:,None]*centers).sum(0)/area
    z=centers-mean
    cov=(a[:,None,None]*(local_cov+z[:,:,None]*z[:,None,:])).sum(0)/area
    return area,mean,(cov+cov.T)*.5


def triangle_frames(triangles):
    """Batched longest-edge tangent bases and 2D local triangles.

    All operations are per-face; no shared chart or neighbor queries.
    """
    t=np.asarray(triangles,np.float64)
    edges=t[:,[1,2,0]]-t
    longest=edges[np.arange(len(t)),np.sum(edges*edges,axis=2).argmax(1)]
    first=longest/np.linalg.norm(longest,axis=1)[:,None]
    cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    twice=np.linalg.norm(cross,axis=1)
    if not np.isfinite(twice).all() or np.any(twice<=0):
        raise ValueError('Degenerate source triangle')
    normal=cross/twice[:,None]
    second=np.cross(normal,first)
    second/=np.linalg.norm(second,axis=1)[:,None]
    first=np.cross(second,normal)
    basis=np.stack((first,second),axis=-1)
    local=np.einsum('nvc,nck->nvk',t-t[:,:1],basis)
    mean=local.mean(1);offset=local-mean[:,None]
    cov=np.einsum('nki,nkj->nij',offset,offset)/12
    return local,basis,normal,twice*.5,mean,cov


def uv_mapping(local,uv):
    """UV = point @ J.T + offset, where columns of J are tangent derivatives."""
    world=(local[1:]-local[:1]).T
    J=(uv[1:]-uv[:1]).T@np.linalg.inv(world)
    offset=uv[0]-J@local[0]
    return J,offset


def decode_statistics(stats,J):
    color=np.clip(np.asarray(stats[:3],float),0,1)
    variance=float(np.clip((stats[3]-color@color)/3,0,.25))
    S=np.array([[stats[4],stats[5]],[stats[5],stats[6]]],np.float64)
    surface=J.T@S@J
    return color,variance,(surface+surface.T)*.5


class TrianglePartition:
    """Build leaf regions solely from source geometry and texture statistics.

    Split an above-threshold region at the best candidate line. Each child must
    carry a positive fraction of parent area, so a positive threshold terminates
    without imposing a point count, depth or global budget.
    """
    def __init__(self,local,settings,pyramid=None,uv=None,constant=None):
        self.local=np.asarray(local,np.float64);self.settings=settings;self.pyramid=pyramid
        self.constant=None if constant is None else np.asarray(constant,np.float64)
        if pyramid is not None:
            self.J,self.offset=uv_mapping(self.local,np.asarray(uv,np.float64))
        elif self.constant is None:
            raise ValueError('Provide texture pyramid or constant linear RGB')
        self.evaluations=0;self.splits=0;self.numerical_stops=0
        self.directions_tested=0
        self.area_limit_splits=0;self.area_only_splits=0
        self.extent_limit_splits=0;self.extent_only_splits=0
        self.aspect_limit_splits=0;self.aspect_only_splits=0
        self.deferred_texture_regions=0
        self.certified_leaf_quadrature_count=0;self.multi_cut_events=0
        if settings.native_geometry:
            from . import texture_native as native
            self._clip=native.clip_halfplane;self._moments=native.polygon_moments;self._area=native.polygon_area
        else:
            self._clip=clip_halfplane;self._moments=polygon_moments;self._area=polygon_area

    def region(self,polygon,*,defer_forced=False):
        self.evaluations+=1
        area,center,cov=self._moments(polygon)
        if (defer_forced and self.settings.defer_forced_texture and self.pyramid is not None
                and self.settings.forced_geometry(cov)):
            self.deferred_texture_regions+=1
            return Region(polygon,area,center,cov,None,None,None,None)
        if defer_forced and self.settings.certified_leaf_quadrature and self.pyramid is not None:
            upper=float(self.settings.error(area,cov,.25))
            if not self.settings.needs_split(area,upper,cov):
                return Region(polygon,area,center,cov,None,None,None,upper,True)
        return self.materialize(Region(polygon,area,center,cov,None,None,None,None))

    def materialize(self,r):
        if r.error is not None:return r
        polygon,area,cov=r.polygon,r.area,r.covariance
        if self.pyramid is None:
            color,variance,S=self.constant,0.,np.zeros((2,2))
        else:
            uv=polygon@self.J.T+self.offset
            # A line/point UV mapping can still carry texture variation over
            # the actual triangle. Integrate quadrature in surface coordinates.
            if polygon_area(uv)<=1e-18:
                stats=self.pyramid.quadrature(polygon,lambda q:q@self.J.T+self.offset)
            else:stats=self.pyramid.query(uv)
            color,variance,S=decode_statistics(stats,self.J)
        r.color=color;r.variance=variance;r.structure=S
        r.error=float(self.settings.error(area,cov,variance))
        return r

    def directions(self,region):
        _,g=np.linalg.eigh(region.covariance)
        evals,v=np.linalg.eigh(region.structure)
        geom=g[:,-1]
        # Eigenvectors of a near-zero tensor are arbitrary.
        if evals[-1]*self.settings.scene_scale_squared<=1e-10 or self.settings.texture_weight==0:
            return [geom]
        opts=[v[:,-1]]
        if evals[0]>=self.settings.secondary_tensor_ratio*evals[-1]:
            opts.append(v[:,0])
        if all(abs(np.dot(geom,d))<.995 for d in opts):
            opts.append(geom)
        return opts

    def split(self,parent):
        best=None
        limit=self.settings.min_child_fraction*parent.area
        for direction in self.directions(parent):
            self.directions_tested+=1
            # Canonical eigenvector sign keeps ties deterministic.
            if direction[np.argmax(np.abs(direction))]<0:direction=-direction
            projection=parent.polygon@direction
            low,high=projection.min(),projection.max()
            if high<=low:continue
            for fraction in (.35,.5,.65):
                cut=low+(high-low)*fraction
                p1=self._clip(parent.polygon,direction,cut)
                p2=self._clip(parent.polygon,-direction,-cut)
                if min(self._area(p1),self._area(p2))<limit:continue
                a,b=self.region(p1),self.region(p2)
                score=a.error+b.error
                if best is None or score<best[0]:best=(score,a,b)
        return None if best is None else best[1:]

    def split_area_only(self,parent):
        # Cut perpendicular to the major covariance axis at the projected
        # midpoint. Prioritize this cut when the extent limit is exceeded.
        _,vectors=np.linalg.eigh(parent.covariance)
        direction=vectors[:,-1]
        if direction[np.argmax(np.abs(direction))]<0:direction=-direction
        self.directions_tested+=1
        proj=parent.polygon@direction
        cut=(float(proj.min())+float(proj.max()))*.5
        p1=self._clip(parent.polygon,direction,cut)
        p2=self._clip(parent.polygon,-direction,-cut)
        if min(self._area(p1),self._area(p2))<self.settings.min_child_fraction*parent.area:
            return self.split(self.materialize(parent))
        return self.region(p1,defer_forced=True),self.region(p2,defer_forced=True)

    def split_multi(self,parent):
        # One direct evenly spaced stack of cuts along the major axis.
        # Recheck each resulting polygon with the same exact stop rules.
        if not self.settings.exceeds_extent(parent.covariance):
            return self.split_area_only(parent)
        limit=self.settings.max_leaf_area_ratio*self.settings.extent_reference_squared
        n=int(math.ceil(math.sqrt(float(extent_area(parent.covariance))/limit)))
        if n<=2:return self.split_area_only(parent)
        _,vec=np.linalg.eigh(parent.covariance);direction=vec[:,-1]
        if direction[np.argmax(np.abs(direction))]<0:direction=-direction
        proj=parent.polygon@direction
        cuts=np.linspace(float(proj.min()),float(proj.max()),n+1)
        polygons=[]
        for i in range(n):
            p=parent.polygon
            if i:p=self._clip(p,-direction,-cuts[i])
            if i+1<n:p=self._clip(p,direction,cuts[i+1])
            if self._area(p)<=0:return self.split_area_only(parent)
            polygons.append(p)
        self.directions_tested+=1;self.multi_cut_events+=1
        return tuple(self.region(p,defer_forced=True) for p in polygons)

    def run(self):
        root=self.region(self.local,defer_forced=True)
        stack=[root];leaves=[]
        while stack:
            r=stack.pop()
            area_exceeded=bool(self.settings.exceeds_area(r.area))
            extent_exceeded=bool(self.settings.exceeds_extent(r.covariance))
            aspect_exceeded=bool(self.settings.exceeds_aspect(r.covariance))
            forced=extent_exceeded or aspect_exceeded
            if not forced:self.materialize(r)
            # A deferred node always uses a geometry cut. The upper bound
            # certifies "only" split counters without querying its texture.
            error_exceeded=(r.error if r.error is not None else
                            self.settings.error(r.area,r.covariance,.25))>self.settings.split_threshold
            if not (area_exceeded or error_exceeded or forced):
                leaves.append(r);continue
            if forced and self.settings.geometry_multi_cut and extent_exceeded:
                children=self.split_multi(r)
            else:
                children=(self.split_area_only(r) if forced or not error_exceeded else self.split(r))
            if children is None:
                # Numerical or geometric degeneracy; expose it in the report.
                self.numerical_stops+=1;leaves.append(self.materialize(r));continue
            ncuts=len(children)-1
            self.splits+=ncuts
            self.area_limit_splits+=ncuts*int(area_exceeded)
            self.area_only_splits+=ncuts*int(area_exceeded and not error_exceeded and not forced)
            self.extent_limit_splits+=ncuts*int(extent_exceeded)
            self.extent_only_splits+=ncuts*int(extent_exceeded and not aspect_exceeded and not area_exceeded and not error_exceeded)
            self.aspect_limit_splits+=ncuts*int(aspect_exceeded)
            self.aspect_only_splits+=ncuts*int(aspect_exceeded and not extent_exceeded and not area_exceeded and not error_exceeded)
            stack.extend(children[::-1])
        area=sum(r.area for r in leaves)
        if abs(area-root.area)>1e-7*root.area:
            raise ArithmeticError('Partition did not preserve triangle area')
        certified=[r for r in leaves if r.quadrature_leaf]
        if certified:
            rgb=self.pyramid.color_quadrature_batch([r.polygon for r in certified],lambda q:q@self.J.T+self.offset)
            for r,col in zip(certified,rgb,strict=True):r.color=col
            self.certified_leaf_quadrature_count=len(certified)
        return leaves
