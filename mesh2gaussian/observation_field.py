"""Camera-free local observation distance from Mesh support and multi-hit rays."""
from pathlib import Path
from collections import defaultdict
import json,math,time
import numpy as np
from scipy.spatial import cKDTree
import warp as wp

# Deterministic probes in the two normal hemispheres.
def directions():
 out=[]
 for sign in (-1.,1.):
  for angle,n in ((0,1),(30,6),(60,8)):
   t=np.deg2rad(angle)
   for phi in np.arange(n)*2*np.pi/n:out.append((np.sin(t)*np.cos(phi),np.sin(t)*np.sin(phi),sign*np.cos(t)))
 return np.array(out,np.float32)

@wp.kernel
def gap_kernel(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),normals:wp.array(dtype=wp.vec3),supports:wp.array(dtype=wp.float32),dirs:wp.array(dtype=wp.vec3),gaps:wp.array2d(dtype=wp.float32)):
 i,j=wp.tid();n=normals[i];axis=wp.vec3(1.0,0.0,0.0)
 if wp.abs(n[0])>0.8:axis=wp.vec3(0.0,1.0,0.0)
 u=wp.normalize(wp.cross(n,axis));v=wp.cross(n,u);q=dirs[j];ray=u*q[0]+v*q[1]+n*q[2];scale=supports[i];eps=scale*1.e-5;reach=scale*16.;offset=float(0.0);best=float(0.0)
 # Traverse thin backing layers; measure substantial free-space intervals between intersections.
 for k in range(6):
  remaining=reach-offset-eps
  if remaining<=0.0:break
  hit=wp.mesh_query_ray(mesh,points[i]+(offset+eps)*ray,ray,remaining)
  if not hit.result:break
  interval=hit.t+eps;best=wp.max(best,interval);offset+=interval
 gaps[i,j]=best

def grouped_bounds(tri,groups):
 by=defaultdict(list)
 for g in groups:
  a,b=g['faces']
  if a<b:by[int(g['object_index'])].append((a,b))
 keys=sorted(by);bounds=[];indices=[]
 if not keys:raise ValueError("No nondegenerate mesh triangles")
 for k in keys:
  spans=by[k];ii=np.concatenate([np.arange(a,b,dtype=np.int32) for a,b in spans]);t=tri[ii];bounds.append((t.min((0,1)),t.max((0,1))));indices.append(ii)
 return keys,np.asarray(bounds,np.float64),indices

def contextual_support(bounds,areas,progress=None):
 lo=bounds[:,0];hi=bounds[:,1];D=np.linalg.norm(hi-lo,axis=1);assert (D>0).all();supports=D.copy();context=D.copy();N=len(D)
 # Local AABB neighbours, bounded by each pair's own extents; distant disconnected copies are excluded.
 for i in range(N):
  if progress and i%128==0:progress("Finding nearby meshes",i,N)
  gap=np.linalg.norm(np.maximum(0,np.maximum(lo-hi[i],lo[i]-hi)),axis=1)
  ok=(gap<=2.0*np.maximum(D[i],D));ix=np.flatnonzero(ok);ix=ix[np.argsort(gap[ix],kind='stable')[:24]]
  # Neighbours can supply context for small pieces, but a huge adjacent wall cannot by itself set their scale.
  local=np.minimum(D[ix],4.*(D[i]+gap[ix]));weights=np.sqrt(np.maximum(areas[ix],1e-300));order=np.argsort(local);cs=np.cumsum(weights[order]);med=local[order[np.searchsorted(cs,cs[-1]*.5)]];supports[i]=max(D[i],med);context[i]=float(np.median(D[ix]))
 return D,supports,context

def area_anchors(tri,face_ids,areas,count):
 c=np.cumsum(areas[face_ids],dtype=np.float64);nt=len(face_ids);i=np.arange(count,dtype=np.float64);chosen=np.minimum(np.searchsorted(c,(i+.5)/count*c[-1]),nt-1);t=tri[face_ids[chosen]].astype(np.float64);a=np.sqrt(np.mod((i+.5)*.6180339887498949,1));b=np.mod((i+.5)*.7548776662466927,1);p=(1-a)[:,None]*t[:,0]+(a*(1-b))[:,None]*t[:,1]+(a*b)[:,None]*t[:,2];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];return p,n

class ObservationField:
 def __init__(self,keys,anchors,offsets,distance,support,detail=1.,width=1280,fov=70.):
  self.keys=np.asarray(keys,np.int64);self.anchors=np.asarray(anchors,np.float64);self.offsets=np.asarray(offsets,np.int64);self.distance=np.asarray(distance,np.float64);self.support=np.asarray(support,np.float64);self.detail=float(detail);self.focal=width/(2*math.tan(math.radians(fov)/2));self.trees={int(k):cKDTree(self.anchors[a:b]) for k,a,b in zip(self.keys,self.offsets[:-1],self.offsets[1:])};self.index={int(k):i for i,k in enumerate(self.keys)}
 def sample(self,world,object_ids,*,groups=None,progress=None):
  out=np.empty(len(world),np.float64)
  # The initial pass already has the face indices for each mesh. Avoid a
  # full scan of object_ids for every single object in a large scene.
  if groups is None:
   groups=((k,np.flatnonzero(object_ids==k)) for k in np.unique(object_ids))
  done=0
  for k,indices in groups:
   i=self.index[int(k)];a,b=self.offsets[i:i+2];n=min(4,b-a)
   for start in range(0,len(indices),131072):
    ix=indices[start:start+131072]
    dd,j=self.trees[int(k)].query(world[ix],k=n)
    dd=np.asarray(dd).reshape(len(ix),n);j=np.asarray(j).reshape(len(ix),n);w=1/(dd/self.support[i]+.03)**2;out[ix]=np.exp((w*np.log(self.distance[a+j])).sum(1)/w.sum(1))
    done+=len(ix)
    if progress:progress("Interpolating distances",done,len(world))
  return out
 def rho(self,world,object_ids):return self.focal*self.detail/self.sample(world,np.asarray(object_ids,np.int64))

def estimate(tri,groups,device='cuda:0',progress=None):
 def update(stage,done=0,total=0):
  nonlocal next_update
  if progress and (not done or done==total or time.monotonic()>=next_update):
   progress(stage,done,total)
   next_update=time.monotonic()+.25
 next_update=0.
 tick=time.perf_counter();t=np.asarray(tri,np.float64);areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5;assert (areas>0).all();keys,bounds,faces=grouped_bounds(t,groups);objarea=np.array([areas[ii].sum() for ii in faces]);diag,support,context=contextual_support(bounds,objarea,update);allp=[];alln=[];alls=[];allc=[];offset=[0];obj=np.empty(len(t),np.int32)
 for ii,k,s,c0 in zip(faces,keys,support,context):
  if progress:update("Placing mesh probes",len(allp),len(keys))
  count=int(np.clip(math.ceil(math.sqrt(len(ii))),24,192));p,n=area_anchors(t,ii,areas,count);allp.append(p);alln.append(n);alls.append(np.full(count,s));allc.append(np.full(count,c0));offset.append(offset[-1]+count);obj[ii]=k
 points=np.concatenate(allp);normals=np.concatenate(alln);sup=np.concatenate(alls);ctx=np.concatenate(allc);origin=(t.min((0,1))+t.max((0,1)))/2;flat=(t.reshape(-1,3)-origin).astype(np.float32);del t
 update("Tracing observation rays")
 wp.config.quiet=True;wp.init();mesh=wp.Mesh(points=wp.array(flat,dtype=wp.vec3,device=device),indices=wp.array(np.arange(len(flat),dtype=np.int32),dtype=wp.int32,device=device));del flat
 ds=directions();g=wp.empty((len(points),len(ds)),dtype=wp.float32,device=device);wp.launch(gap_kernel,dim=g.shape,device=device,inputs=[mesh.id,wp.array((points-origin).astype(np.float32),dtype=wp.vec3,device=device),wp.array(normals.astype(np.float32),dtype=wp.vec3,device=device),wp.array(sup.astype(np.float32),dtype=wp.float32,device=device),wp.array(ds,dtype=wp.vec3,device=device),g]);gap=g.numpy().astype(np.float64);del mesh,g
 valid=gap>=np.minimum(.02*sup,.1*ctx)[:,None];fraction=valid.mean(1);dist=np.empty(len(points),np.float64);open_mask=fraction<.4
 # An open surface uses its local support; sufficiently enclosed locations use robust free-space gaps.
 dist[open_mask]=2.*sup[open_mask]
 # Group equally sized rows to evaluate the same quantile in vector batches.
 hits=valid.sum(axis=1)
 for count in np.unique(hits[~open_mask]):
  ix=np.flatnonzero((hits==count)&~open_mask)
  dist[ix]=np.quantile(gap[ix][valid[ix]].reshape(len(ix),count),.75,axis=1)
 dist=np.minimum(np.maximum(dist,np.maximum(.02*sup,.75*ctx)),12.*sup);assert np.isfinite(dist).all() and (dist>0).all()
 field=ObservationField(keys,points,offset,dist,support);d0=field.sample(np.asarray(tri,np.float64).mean(1),obj,groups=zip(keys,faces),progress=update if progress else None);q=np.array([0,.1,.25,.5,.75,.9,1]);idx=np.argsort(d0);ac=np.cumsum(areas[idx]);aw=np.interp(q,ac/ac[-1],d0[idx]);report=dict(seconds=time.perf_counter()-tick,objects=len(keys),anchors=len(points),rays_per_anchor=len(ds),open_anchor_fraction=float(open_mask.mean()),distance_quantiles=q.tolist(),face_distance_percentiles=np.quantile(d0,q).tolist(),area_weighted_distance_percentiles=aw.tolist(),support_percentiles=np.quantile(support,q).tolist(),policy=dict(anchors='area-weighted deterministic surface samples per Mesh object; inverse-distance interpolation in log distance',neighbours='24 nearby AABBs, clipped weighted-median support',max_ray_hits=6,reach_support=16.,min_meaningful_gap='min(0.02 * support, 0.10 * context)',minimum_finite_ray_fraction=.4,finite_gap_quantile=.75,open_distance_support=2.,distance_floor_context=.75,distance_clamp_support=[.02,12.]));arr=dict(keys=np.asarray(keys),anchors=points,offsets=np.asarray(offset),anchor_distance=dist,support=support,context=context,anchor_hit_fraction=fraction,face_distance=d0,face_object=obj);return arr,report

def save_field(path,tri,groups,device='cuda:0'):
 path=Path(path);path.mkdir(parents=True,exist_ok=True);arr,rec=estimate(tri,groups,device);np.savez(path/'observation_field.npz',**arr);(path/'observation_report.json').write_text(json.dumps(rec,indent=2)+chr(10));return arr,rec
