"""Forward texture split direction policies, shared independent RMS and size limits."""
from dataclasses import dataclass
import math
import numpy as np
from .texture_partition import Region
from .local_partition import LocalPartition,LocalSettings

@dataclass(frozen=True)
class DirectionSettings(LocalSettings):
    direction_mode: str='balanced'
    aspect_guard: float=4.
    def __post_init__(self):
        super().__post_init__()
        if self.direction_mode not in ('dominant','geometry','balanced','gain'):
            raise ValueError('Invalid direction mode')
        if not (np.isfinite(self.aspect_guard) and self.aspect_guard>1):raise ValueError('Invalid aspect guard')

def aspect(c):
    v=np.linalg.eigvalsh(c);return math.sqrt(max(v[1],1e-300)/max(v[0],v[1]*1e-16,1e-300))

class DirectionPartition(LocalPartition):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.guard_fallbacks=0;self.lookahead_queries=0
    def cut(self,r,d):
        self.directions_tested+=1
        if d[np.argmax(np.abs(d))]<0:d=-d
        proj=r.polygon@d;cut=(float(proj.min())+float(proj.max()))*.5
        p1=self._clip(r.polygon,d,cut);p2=self._clip(r.polygon,-d,-cut)
        if min(self._area(p1),self._area(p2))<self.settings.min_child_fraction*r.area:return None
        out=[]
        for p in (p1,p2):
            self.evaluations+=1;a,c,cov=self._moments(p)
            out.append(Region(p,a,c,cov,None,None,None,None))
        return tuple(out)
    def split_display(self,r):
        s=self.settings
        if s.direction_mode=='dominant':return super().split_display(r)
        val,vec=np.linalg.eigh(r.covariance);major=vec[:,-1];minor=vec[:,0]
        ar=aspect(r.covariance)
        if s.direction_mode=='geometry':return self.cut(r,major)
        if ar>s.aspect_guard:
            self.guard_fallbacks+=1;return self.cut(r,major)
        if s.direction_mode=='balanced':
            # First-order color variance contribution along each geometric axis.
            projected=vec.T@r.display_structure@vec
            importance=np.maximum(val,0)*np.maximum(np.diag(projected),0)
            chosen=vec[:,int(np.argmax(importance))]
            out=self.cut(r,chosen)
            if out is not None and (abs(np.dot(chosen,major))>.99999 or
                                     max(aspect(x.covariance) for x in out)<=s.aspect_guard):
                return out
            self.guard_fallbacks+=1
            return self.cut(r,major)
        # Actual display texture variance on two midpoint candidates, with local
        # shape guard. Both options produce two children and have the same cost
        # in Gaussian count. No image rendering or trained parameters.
        d=np.linalg.eigh(r.display_structure)[1][:,-1]
        a=self.cut(r,major)
        if a is None:return self.cut(r,d)
        if abs(np.dot(d,major))>.995:return a
        b=self.cut(r,d)
        if b is None or max(aspect(x.covariance) for x in b)>s.aspect_guard:
            self.guard_fallbacks+=1;return a
        def score(children):
            out=0.
            for c in children:
                self.display_stats(c);self.lookahead_queries+=1
                out+=c.area*c.display_variance
            return out
        return b if score(b)<score(a) else a
