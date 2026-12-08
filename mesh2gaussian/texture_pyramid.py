"""Cached color moments and structure-tensor hierarchy for repeated UV textures."""
from collections import OrderedDict
from threading import Lock
import math

import numpy as np

# Degree-five symmetric triangle quadrature, weights sum to one.
QUAD_BARY = np.array([[1/3,1/3,1/3],
                     [.059715871789770,.470142064105115,.470142064105115],
                     [.470142064105115,.059715871789770,.470142064105115],
                     [.470142064105115,.470142064105115,.059715871789770],
                     [.797426985353087,.101286507323456,.101286507323456],
                     [.101286507323456,.797426985353087,.101286507323456],
                     [.101286507323456,.101286507323456,.797426985353087]], np.float64)
QUAD_WEIGHT = np.array([.225]+[.132394152788506]*3+[.125939180544827]*3)
QUAD_WEIGHT /= QUAD_WEIGHT.sum()


def polygon_area(poly):
    if len(poly)<3:
        return 0.
    # Translation avoids cancellation for repeated, large UV coordinates.
    a = np.asarray(poly, np.float64)-poly[0]
    return float(.5*abs(np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))))


def clip_halfplane(poly, direction, threshold):
    """Keep dot(direction, point) <= threshold for a convex polygon."""
    poly = np.asarray(poly, np.float64)
    if not len(poly):
        return np.empty((0,2),np.float64)
    value = poly@direction-threshold
    out=[]
    for i,p in enumerate(poly):
        j=(i+1)%len(poly);q=poly[j];a,b=value[i],value[j]
        if a<=0:
            out.append(p)
        if (a<0<b) or (b<0<a):
            out.append(p+(q-p)*(a/(a-b)))
    return np.asarray(out,dtype=np.float64).reshape(-1,2)


def clip_box(poly, low, high):
    for axis in range(2):
        d=np.eye(2)[axis]
        poly=clip_halfplane(poly,d,high[axis])
        poly=clip_halfplane(poly,-d,-low[axis])
        if len(poly)<3:
            return np.empty((0,2),np.float64)
    return poly


def linear_lookup(image,uv):
    """Bilinear repeat interpolation of already linear texture or stat channels."""
    height,width=image.shape[:2]
    uv=np.remainder(np.asarray(uv,np.float64),1.)
    xy=np.column_stack((uv[:,0]*width-.5,(1-uv[:,1])*height-.5))
    lo=np.floor(xy).astype(np.int64);f=xy-lo
    x,y=lo[:,0],lo[:,1]
    return ((1-f[:,0:1])*(1-f[:,1:2])*image[y%height,x%width]
       +f[:,0:1]*(1-f[:,1:2])*image[y%height,(x+1)%width]
       +(1-f[:,0:1])*f[:,1:2]*image[(y+1)%height,x%width]
       +f[:,0:1]*f[:,1:2]*image[(y+1)%height,(x+1)%width])


def polygon_quadrature(poly):
    """Surface-domain quadrature points and normalized area weights."""
    t=np.stack((np.repeat(poly[:1],len(poly)-2,axis=0),poly[1:-1],poly[2:]),axis=1)
    e=t[:,1:]-t[:,:1]
    area=np.abs(e[:,0,0]*e[:,1,1]-e[:,0,1]*e[:,1,0])*.5
    if area.sum()<=0:
        return poly.mean(0,keepdims=True),np.ones(1)
    q=np.einsum('ki,nij->nkj',QUAD_BARY,t).reshape(-1,2)
    w=(area[:,None]*QUAD_WEIGHT).ravel()/area.sum()
    return q,w


class TexturePyramid:
    """Seven additive stats: linear RGB, squared RGB norm, S_uu, S_uv, S_vv.

    Derivatives use normalized UV units, with the positive V direction upwards.
    A block stores sums, not gradients of downsampled colors.
    """
    def __init__(self,linear_rgb,boundary_level=3,native=False):
        rgb=np.asarray(linear_rgb,dtype=np.float32)
        if rgb.ndim!=3 or rgb.shape[-1]!=3 or min(rgb.shape[:2])<1:
            raise ValueError('Expected HxWx3 texture')
        self.height,self.width=rgb.shape[:2]
        self.boundary_level=max(0,int(boundary_level))
        # Repeat boundary condition matches the existing Blender texture adapter.
        # The input image rows run downwards, opposite to positive UV v.
        # Gradients and products are computed before pooling.
        du=(np.roll(rgb,-1,axis=1)-np.roll(rgb,1,axis=1))*(self.width*.5)
        dv=(np.roll(rgb,1,axis=0)-np.roll(rgb,-1,axis=0))*(self.height*.5)
        stats=np.empty((*rgb.shape[:2],7),np.float32)
        stats[...,:3]=rgb
        stats[...,3]=(rgb*rgb).sum(-1)
        stats[...,4]=(du*du).sum(-1)
        stats[...,5]=(du*dv).sum(-1)
        stats[...,6]=(dv*dv).sum(-1)
        self.levels=[stats]
        while max(stats.shape[:2])>1:
            h,w=stats.shape[:2]
            pad=np.pad(stats,((0,h%2),(0,w%2),(0,0)))
            stats=pad.reshape((h+1)//2,2,(w+1)//2,2,7).sum((1,3),dtype=np.float32)
            self.levels.append(stats)
        self._prepare_queries(native)

    @classmethod
    def from_levels(cls,levels,boundary_level=3,native=False):
        """Adopt already computed float32 sum-pyramid levels."""
        self=cls.__new__(cls)
        self.levels=levels
        self.height,self.width=levels[0].shape[:2]
        self.boundary_level=max(0,int(boundary_level))
        self._prepare_queries(native)
        return self

    def _prepare_queries(self,native):
        self.row_prefix={}
        self._lock=Lock()
        self.native=bool(native)
        self.native_tile=None
        if self.native:
            from .texture_native import ExactTile,clip_box_areas
            self.native_tile=ExactTile(self.levels,self.width,self.height)
            self.native_clip_box_areas=clip_box_areas
        self.fallback_queries=0
        self.queries=0

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.levels)+sum(x.nbytes for x in self.row_prefix.values())

    def quadrature(self,poly,mapping=None):
        q,w=polygon_quadrature(poly)
        if mapping is not None:q=mapping(q)
        return w@linear_lookup(self.levels[0],q)

    def color_quadrature_batch(self,polygons,mapping,chunk=8192):
        """Seven-point quadrature on polygon fans, batched in surface coordinates."""
        out=np.empty((len(polygons),3),np.float64)
        for start in range(0,len(polygons),chunk):
            batch=polygons[start:start+chunk]
            fans=[];weights=[];owners=[]
            for i,poly in enumerate(batch):
                t=np.stack((np.repeat(poly[:1],len(poly)-2,axis=0),poly[1:-1],poly[2:]),axis=1)
                e=t[:,1:]-t[:,:1]
                a=np.abs(e[:,0,0]*e[:,1,1]-e[:,0,1]*e[:,1,0])*.5
                if a.sum()<=0:raise ValueError('Degenerate certified leaf')
                fans.append(t);weights.append(a/a.sum());owners.append(np.full(len(t),i,np.int64))
            t=np.concatenate(fans);a=np.concatenate(weights);owner=np.repeat(np.concatenate(owners),len(QUAD_WEIGHT))
            uv=mapping(t.reshape(-1,2)).reshape(t.shape)
            q=np.einsum('ki,nij->nkj',QUAD_BARY,uv).reshape(-1,2)
            w=(a[:,None]*QUAD_WEIGHT).ravel()
            rgb=linear_lookup(self.levels[0][...,:3],q)
            out[start:start+len(batch)]=np.column_stack([np.bincount(owner,weights=w*rgb[:,k],minlength=len(batch)) for k in range(3)])
        return out

    def _tile(self,poly):
        """Aggregate a single clipped UV tile in pixel coordinates."""
        wh=np.array([self.width,self.height],np.float64)
        p=np.column_stack((poly[:,0]*wh[0],(1-poly[:,1])*wh[1]))
        if self.native_tile is not None:
            span=np.ptp(p,axis=0)
            effective=min(self.boundary_level,max(0,int(math.floor(math.log2(max(1.,span.max()/8))))))
            if effective==0:return self.native_tile(p)
        if polygon_area(p)<=1e-15:
            return np.zeros(7),0.
        signed=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        if signed<0:p=p[::-1]
        edges=np.roll(p,-1,axis=0)-p
        normals=np.column_stack((-edges[:,1],edges[:,0]))
        offsets=np.einsum('ij,ij->i',normals,p)
        bbox_lo=p.min(0);bbox_hi=p.max(0)
        nodes=np.array([[0,0]],dtype=np.int64) # x, y at coarsest level
        total=np.zeros(7,np.float64)
        mass=0.
        for level in range(len(self.levels)-1,-1,-1):
            if not len(nodes):break
            block=1<<level
            a=nodes*block;b=np.minimum(a+block,wh)
            valid=(b>a).all(1)&(a<=bbox_hi).all(1)&(b>=bbox_lo).all(1)
            nodes,a,b=nodes[valid],a[valid],b[valid]
            if not len(nodes):break
            # Test box corners against all polygon halfplanes.
            minimum=(np.where(normals[None]>=0,a[:,None],b[:,None])*normals[None]).sum(2)-offsets
            maximum=(np.where(normals[None]>=0,b[:,None],a[:,None])*normals[None]).sum(2)-offsets
            hit=(maximum>=-1e-10).all(1)
            full=hit&(minimum>=-1e-10).all(1)
            if full.any():
                n=nodes[full];total+=self.levels[level][n[:,1],n[:,0]].sum(0,dtype=np.float64)
                mass+=float(np.prod(b[full]-a[full],axis=1).sum())
            partial=hit&~full
            nodes,a,b=nodes[partial],a[partial],b[partial]
            if not len(nodes):break
            boundary_level=min(self.boundary_level,max(0,int(math.floor(math.log2(max(1.,(bbox_hi-bbox_lo).max()/8))))))
            if level<=boundary_level:
                box_area=np.prod(b-a,axis=1)
                if level==0:
                    fraction=(self.native_clip_box_areas(p,a,b) if self.native else
                              np.array([polygon_area(clip_box(p,lo,hi)) for lo,hi in zip(a,b)]))
                else:
                    # Vectorized subpixel boundary coverage; only boundary
                    # blocks use this approximation. Tiny missed intersections
                    # are recovered by geometric clipping.
                    q=(np.arange(4)+.5)/4
                    xx,yy=np.meshgrid(q,q)
                    pos=a[:,None,:]+np.column_stack((xx.ravel(),yy.ravel()))[None]*(b-a)[:,None,:]
                    hit=((pos@normals.T-offsets)>=-1e-10).all(2)
                    fraction=box_area*hit.mean(1)
                    missing=np.flatnonzero(fraction==0)
                    if self.native and len(missing):fraction[missing]=self.native_clip_box_areas(p,a[missing],b[missing])
                    else:
                        for i in missing:fraction[i]=polygon_area(clip_box(p,a[i],b[i]))
                values=self.levels[level][nodes[:,1],nodes[:,0]]
                total+=(values*(fraction/box_area)[:,None]).sum(0,dtype=np.float64)
                mass+=float(fraction.sum())
                break
            nodes=(nodes[:,None,:]*2+np.array([[0,0],[1,0],[0,1],[1,1]]))[...].reshape(-1,2)
            h,w=self.levels[level-1].shape[:2]
            nodes=nodes[(nodes[:,0]<w)&(nodes[:,1]<h)]
        return total,mass

    def _scanline_tile(self,poly):
        """Fast convex-polygon integration on an appropriate sum-pyramid level.

        Row prefix sums are lazy, shared by all faces of this texture. Four
        subrow samples estimate clipped block coverage; x integration uses
        exact intervals. Level zero uses the exact clipping reference path.
        """
        p=np.column_stack((poly[:,0]*self.width,(1-poly[:,1])*self.height))
        span=np.ptp(p,axis=0)
        level=min(self.boundary_level,len(self.levels)-1,
                  max(0,int(math.floor(math.log2(max(1.,span.max()/8))))))
        if level==0:
            return self._tile(poly)
        values=self.levels[level];ny,nx=values.shape[:2];block=1<<level
        if level not in self.row_prefix:
            with self._lock:
                if level not in self.row_prefix:
                    prefix=np.zeros((ny,nx+1,7),np.float64)
                    np.cumsum(values,axis=1,dtype=np.float64,out=prefix[:,1:])
                    self.row_prefix[level]=prefix
        prefix=self.row_prefix[level]
        low=max(0,int(math.floor(p[:,1].min()/block)))
        high=min(ny,int(math.ceil(p[:,1].max()/block)))
        if high<=low:return self._tile(poly)
        rows=np.arange(low,high)
        heights=np.minimum(block,self.height-rows*block)
        y=(rows[:,None]*block+heights[:,None]*(np.arange(4)+.5)/4).ravel()
        rows=np.repeat(rows,4);rh=np.repeat(heights,4)
        a=p;b=np.roll(p,-1,axis=0);den=b[:,1]-a[:,1]
        good=((a[None,:,1]<=y[:,None])&(y[:,None]<b[None,:,1]))|((b[None,:,1]<=y[:,None])&(y[:,None]<a[None,:,1]))
        intersections=a[None,:,0]+(y[:,None]-a[None,:,1])*(b[None,:,0]-a[None,:,0])/np.where(den==0,1,den)
        xl=np.where(good,intersections,np.inf).min(1)
        xr=np.where(good,intersections,-np.inf).max(1)
        xl=np.clip(xl,0,self.width);xr=np.clip(xr,0,self.width)
        keep=xr>xl
        if not keep.any():return self._tile(poly)
        xl,xr,rows,rh=xl[keep],xr[keep],rows[keep],rh[keep]
        li=np.minimum(nx-1,np.floor(xl/block).astype(int))
        ri=np.minimum(nx-1,np.floor(np.nextafter(xr,-np.inf)/block).astype(int))
        lw=np.minimum(block,self.width-li*block);rw=np.minimum(block,self.width-ri*block)
        single=li==ri
        sums=np.zeros((len(rows),7),np.float64)
        if single.any():
            t=single;sums[t]=values[rows[t],li[t]]*((xr[t]-xl[t])/lw[t])[:,None]
        diff=~single
        if diff.any():
            t=diff;l,r=li[t],ri[t];rr=rows[t]
            sums[t]=prefix[rr,r]-prefix[rr,l+1]
            sums[t]+=values[rr,l]*((l*block+lw[t]-xl[t])/lw[t])[:,None]
            sums[t]+=values[rr,r]*((xr[t]-r*block)/rw[t])[:,None]
        return sums.sum(0)*.25,float(np.sum((xr-xl)*rh)*.25)

    def query(self,uv_poly):
        """Average additive stats on the actual convex UV polygon, with repeat.

        Coarse-level queries use row-prefix integration with subrow sampling; level zero gives exact piecewise
        constant texel integration. Extremely wide repeat footprints use
        bounded source quadrature rather than enumerating every repeated tile.
        """
        with self._lock:self.queries+=1
        p=np.asarray(uv_poly,np.float64)
        if polygon_area(p)<=1e-18:
            with self._lock:self.fallback_queries+=1
            return self.quadrature(p)
        if self.boundary_level>0 and (np.ptp(p,axis=0)*[self.width,self.height]).max()<=4:
            with self._lock:self.fallback_queries+=1
            return self.quadrature(p)
        lower=np.floor(p.min(0));upper=np.ceil(p.max(0))
        lengths=upper-lower
        if not np.isfinite(lengths).all() or np.prod(lengths)>256 or max(abs(lower).max(),abs(upper).max())>2**52:
            with self._lock:self.fallback_queries+=1
            return self.quadrature(p)
        total=np.zeros(7);mass=0.
        for y in range(int(lower[1]),int(upper[1])):
            for x in range(int(lower[0]),int(upper[0])):
                tile=np.array([x,y],np.float64)
                q=clip_box(p,tile,tile+1.)-tile
                if polygon_area(q)<=1e-18:continue
                part,n=self._scanline_tile(q);total+=part;mass+=n
        if mass<=0:
            with self._lock:self.fallback_queries+=1
            return self.quadrature(p)
        return total/mass


class TextureCache:
    """Bounded per-image lazy linear texture and pyramid cache."""
    def __init__(self,loader,max_bytes=512*1024**2,boundary_level=3,native=False,cuda_pyramid=False):
        self.loader=loader;self.max_bytes=max_bytes;self.boundary_level=boundary_level
        self.items=OrderedDict();self.builds=0;self.native=native;self.cuda_pyramid=cuda_pyramid

    def get(self,image,need_pyramid=False):
        from .color import linear_texture
        key=image.as_pointer()
        if key in self.items:
            rgb,pyr=self.items.pop(key)
        else:
            rgb,pyr=linear_texture(self.loader(image)),None
        if need_pyramid and pyr is None:
            if self.cuda_pyramid:
                from .texture_query_cuda import LazyCudaPyramid
                pyr=LazyCudaPyramid(rgb,self.boundary_level,self.native)
            else:pyr=TexturePyramid(rgb,self.boundary_level,native=self.native)
            self.builds+=1
        self.items[key]=(rgb,pyr)
        def size():
            return sum(a.nbytes+(b.nbytes if b is not None else 0) for a,b in self.items.values())
        while len(self.items)>1 and size()>self.max_bytes:
            self.items.popitem(last=False)
        return rgb,pyr
