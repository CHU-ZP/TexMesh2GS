"""Research-only integration of covariance-weighted cuts and local display RMS."""
import time
import numpy as np
from .texture_partition import TrianglePartition, Region, tangent_aspect_ratio
from .direction import DirectionPartition
from .texture_cuda import LEAF_DTYPE
from .texture_query_cuda import cached_pyramid

class WeightedLegacyPartition(TrianglePartition):
    """Replace only the legacy texture-driven candidate search, not forced geometry."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.weighted_calls=0
        self.guard_fallbacks=0

    def split(self,r):
        if self.pyramid is None or self.settings.texture_weight==0:
            return super().split(r)
        self.weighted_calls+=1
        val,vec=np.linalg.eigh(r.covariance)
        major=vec[:,-1]
        def cut(d):
            self.directions_tested+=1
            if d[np.argmax(np.abs(d))]<0:d=-d
            proj=r.polygon@d
            mid=(float(proj.min())+float(proj.max()))*.5
            p1=self._clip(r.polygon,d,mid);p2=self._clip(r.polygon,-d,-mid)
            if min(self._area(p1),self._area(p2))<self.settings.min_child_fraction*r.area:return None
            out=[]
            for p in (p1,p2):
                self.evaluations+=1
                a,c,cov=self._moments(p)
                out.append(Region(p,a,c,cov,None,None,None,None))
            return tuple(out)
        if tangent_aspect_ratio(r.covariance)>4:
            self.guard_fallbacks+=1;chosen=major
        else:
            w=np.maximum(val,0)*np.maximum(np.diag(vec.T@r.structure@vec),0)
            chosen=vec[:,int(np.argmax(w))]
        children=cut(chosen)
        if children is not None and (abs(np.dot(chosen,major))>.99999 or
                                     max(tangent_aspect_ratio(x.covariance) for x in children)<=4):
            return tuple(self.region(x.polygon,defer_forced=True) for x in children)
        self.guard_fallbacks+=1
        children=cut(major)
        if children is not None:
            return tuple(self.region(x.polygon,defer_forced=True) for x in children)
        return super().split(r)

def display_gate(display,leaves,local,uv,rms):
    """Return a conservative mask: query failures and ambiguous thresholds stay on CPU."""
    from .texture_partition import uv_mapping
    n=len(leaves)
    if not n:return np.zeros(0,bool),0
    J=np.swapaxes(uv[:,1:]-uv[:,:1],1,2)@np.linalg.inv(np.swapaxes(local[:,1:]-local[:,:1],1,2))
    off=uv[:,0]-np.einsum('nij,nj->ni',J,local[:,0])
    mappings=np.column_stack((J.reshape(-1,4),off))
    try:stats,modes=cached_pyramid(display).query(leaves,mappings)
    except RuntimeError:return np.ones(n,bool),n
    color=np.clip(stats[:,:3],0,1)
    variance=np.clip((stats[:,3]-np.einsum('ni,ni->n',color,color))/3,0,.25)
    # The CUDA/CPU pyramid implementations can differ slightly in rounding.
    # Send ambiguous regions to the original CPU path.
    invalid=(modes<0)|~np.isfinite(stats).all(1)
    return invalid|(variance>=rms*rms-1e-7),int(invalid.sum())

def root_gate(display,local,uv,area,center,covariance,rms,cuda):
    n=len(local)
    if not n:return np.zeros(0,bool),0
    if cuda:
        leaves=np.zeros(n,LEAF_DTYPE);leaves['n']=3
        leaves['polygon'][:,:3]=local
        leaves['moment']=np.column_stack((area,center,covariance[:,0,0],covariance[:,0,1],covariance[:,1,1]))
        return display_gate(display,leaves,local,uv,rms)
    # Reuse the exact source display-pyramid statistics for direct-root decisions.
    bad=np.zeros(n,bool)
    from .texture_partition import uv_mapping,decode_statistics
    from .texture_pyramid import polygon_area
    for i,p in enumerate(uv):
        j,off=uv_mapping(local[i],p)
        st=display.quadrature(local[i],lambda q:q@j.T+off) if polygon_area(p)<=1e-18 else display.query(p)
        _,v,_=decode_statistics(st,j)
        bad[i]=v>rms*rms
    return bad,0
