"""Camera-free local-observation Mesh2Gaussian; CPU and CUDA implementation."""
from pathlib import Path
from contextlib import ExitStack
from collections import OrderedDict
from types import SimpleNamespace
import math,json,time,tempfile
import numpy as np
from numpy.lib.format import open_memmap
from .io import DTYPE,_write_ply_header,digest
from .mesh_geometry import extract_geometry
from .texture_pack_cuda import CudaFrameCache,PackBuffer
from .texture_cuda import LEAF_DTYPE,CudaGeometry,cuda_direct_colors
from .local_cuda import root_leaves,mapping,variance,cuda_cut,exact_region_stats
from .texture_query_cuda import cached_pyramid
from .texture_pyramid import TextureCache
from .color import srgb_to_linear
from .texture_partition import tangent_aspect_ratio,DEFAULT_SIGMA_MULTIPLIER,decode_statistics
from .texture_native import polygon_moments,polygon_area,clip_halfplane
from .blend import load_texture


from .local_cuda import LazyDisplayPyramid
from .texture_query_cuda import LazyCudaPyramid
from .color import linear_to_srgb
from .texture_partition import extent_area
from .texture_partition_initialization import face_uniform,_direct_colors
RMS=8/255; RMAX=32.; RMIN=4.; MIN_PIXEL_AREA=4.; FACE_PIXEL_AREA=1.; UV_MIN_PIXELS=1.; ASPECT=4.; MAX_DEPTH=32; CHUNK=8192; MAX_WAVE=65536
from . import LOCAL_OBSERVATION_VERSION as VERSION
CUT=SimpleNamespace(min_child_fraction=.05,aspect_guard=ASPECT)
SIGMA=DEFAULT_SIGMA_MULTIPLIER

def cpu_cut(p,jm,st,is_texture):
 poly=p['polygon'][:p['n']];m=p['moment'];cov=CudaGeometry._cov(m[None])[0];val,vec=np.linalg.eigh(cov);major=vec[:,-1];chosen=major
 if is_texture and tangent_aspect_ratio(cov)<=ASPECT:
  _,_,S=decode_statistics(st,jm[:4].reshape(2,2));w=np.maximum(val,0)*np.maximum(np.diag(vec.T@S@vec),0);chosen=vec[:,int(np.argmax(w))]
 def cut(d):
  d=d.copy();d*=1 if d[np.argmax(np.abs(d))]>=0 else -1;v=poly@d;mid=(v.min()+v.max())*.5
  pp=(clip_halfplane(poly,d,mid),clip_halfplane(poly,-d,-mid))
  if any(len(q)<3 or len(q)>16 or polygon_area(q)<.05*m[0] for q in pp):return None
  out=np.zeros(2,LEAF_DTYPE)
  for i,q in enumerate(pp):
   a,c,C=polygon_moments(q);out[i]['root']=p['root'];out[i]['n']=len(q);out[i]['depth']=p['depth']+1;out[i]['key']=p['key']|(np.uint64(1)<<np.uint64(63-int(p['depth']))) if i else p['key'];out[i]['polygon'][:len(q)]=q;out[i]['moment']=[a,*c,C[0,0],C[0,1],C[1,1]]
  if abs(out['moment'][:,0].sum()-m[0])>1e-7*m[0]:return None
  return out
 q=cut(chosen)
 if q is None or (abs(chosen@major)<.99999 and tangent_aspect_ratio(CudaGeometry._cov(q['moment'])).max()>ASPECT):q=cut(major)
 return q

from .observation_field import ObservationField,estimate

class MipCache:
 def __init__(self,device="cuda",max_bytes=512*1024**2):
  self.key=None;self.rgb=[];self.pairs={};self.linear={};self.device=device
  self.items=OrderedDict();self.max_bytes=max_bytes
 def reset(self,image,rgb):
  k=image.as_pointer()
  if self.key==k:return
  self.key=k
  if self.device=="cuda" and k in self.items:
   self.rgb,self.pairs,self.linear=self.items.pop(k)
  else:self.rgb=[rgb];self.pairs={};self.linear={}
  if self.device=="cuda":
   self.items[k]=(self.rgb,self.pairs,self.linear)
   self.trim()
 def trim(self):
  if self.device!="cuda":return
  def size(entry):
   rgb,pairs,linear=entry
   return sum(a.nbytes for a in rgb)+sum(p.nbytes+p.rgb.nbytes for _,p in pairs.values())+sum(p.nbytes for p in linear.values())
  while len(self.items)>1 and sum(size(e) for e in self.items.values())>self.max_bytes:
   self.items.popitem(last=False)
 def level(self,l):
  while len(self.rgb)<=l:
   q=self.rgb[-1];h,w=q.shape[:2]
   if h==w==1:self.rgb.append(q);continue
   x=np.pad(q,((0,h%2),(0,w%2),(0,0)),mode='wrap');self.rgb.append((x[0::2,0::2]+x[1::2,0::2]+x[0::2,1::2]+x[1::2,1::2])*.25)
  return self.rgb[l]
 def color(self,l):
  if l not in self.linear:
   from .resident_cuda import LazyColorPyramid
   self.linear[l]=LazyColorPyramid(self.level(l),0,True)
  return self.linear[l]
 def pair(self,l):
  if l not in self.pairs:
   rgb=self.level(l)
   if self.device=='cpu':
    from .local_cpu import LazyCpuPyramid,LazyCpuDisplayPyramid
    self.pairs[l]=(LazyCpuPyramid(rgb,3,True),LazyCpuDisplayPyramid(linear_to_srgb(rgb).astype(np.float32),3,True))
   else:
    from .resident_cuda import ResidentDisplayPyramid
    self.pairs[l]=(self.color(l),ResidentDisplayPyramid(linear_to_srgb(rgb).astype(np.float32),3,True))
  return self.level(l),*self.pairs[l]

def mip_levels(loc,uv,rho,texture):
 if len(loc)==0:return np.empty(0,np.int32)
 J=mapping(loc,uv)[:,:4].reshape(-1,2,2);J=J*np.array(texture.shape[:2][::-1])[None,:,None];ss=(J*J).sum((1,2));det=np.linalg.det(J);sv=np.sqrt(.5*(ss+np.sqrt(np.maximum(0,ss*ss-4*det*det))));ratio=sv/np.maximum(rho,1e-300);lev=np.floor(np.log2(np.maximum(1,ratio))).astype(np.int32);return np.clip(lev,0,math.ceil(math.log2(max(texture.shape[:2]))))

def uv_span(p,maps,sz):
 mp=maps[p['root']];q=np.einsum('nvi,nji->nvj',p['polygon'],mp[:,:4].reshape(-1,2,2))+mp[:,None,4:];valid=np.arange(16)[None,:]<p['n'][:,None]
 lo=np.where(valid[...,None],q,np.inf).min(1);hi=np.where(valid[...,None],q,-np.inf).max(1);return np.max((hi-lo)*sz,axis=1)

def radius(cov,rho):return (3*SIGMA/np.sqrt(12.))*np.sqrt(np.maximum(0,extent_area(cov)))*rho

def _refine_host(initial,maps,base,basis,rho0,vm,projection,display,pyramid,rgb,const,stats,device):
 if device=='cpu':
  from .local_cpu import cpu_cut_batch
  split_fn=cpu_cut_batch
 else:split_fn=cuda_cut
 frontier=[initial];leaves=[];count=0;tex=display is not None;sz=np.array(rgb.shape[:2][::-1]) if tex else None
 while frontier:
  p=frontier.pop()
  if len(p)>MAX_WAVE:frontier.append(p[MAX_WAVE:]);p=p[:MAX_WAVE]
  stats['waves']+=1;root=p['root'];m=p['moment'];C=CudaGeometry._cov(m);rho=rho0[root].copy();child=p['depth']>0
  if child.any():
   j=root[child];world=base[j]+np.einsum('nij,nj->ni',basis[j],m[child,1:3]);rho[child]=projection.rho(world,vm[j])
  rr=radius(C,rho);geometry_ex=rr>RMAX;active=(~geometry_ex)&(rr>RMIN)&(m[:,0]*rho*rho>MIN_PIXEL_AREA) if tex else np.zeros(len(p),bool)
  if tex and active.any():
   ix=np.flatnonzero(active);active[ix[uv_span(p[ix],maps,sz)<=UV_MIN_PIXELS]]=False
  st=np.zeros((len(p),7),np.float64);texture_ex=np.zeros(len(p),bool)
  if active.any():
   ix=np.flatnonzero(active);q,mode=cached_pyramid(display).query(p[ix],maps[root[ix]]);_,v=variance(q);stats['texture_queries']+=len(ix);bad=(mode<0)|~np.isfinite(q).all(1)|(np.abs(v-RMS**2)<1e-7)
   for j in np.flatnonzero(bad):q[j]=exact_region_stats(display,p[ix[j]],maps[root[ix[j]]])
   stats['cpu_texture_queries']+=int(bad.sum());_,v=variance(q);assert np.isfinite(q).all();st[ix]=q;texture_ex[ix]=v>RMS**2
  split=geometry_ex|texture_ex;depth_stop=split&(p['depth']>=MAX_DEPTH);stats['depth_stops']+=int(depth_stop.sum());split&=~depth_stop;done=~split
  if done.any():leaves.append(p[done]);count+=int(done.sum());stats['max_leaf_radius_pixels']=max(stats['max_leaf_radius_pixels'],float(rr[done].max()))
  if not split.any():continue
  ix=np.flatnonzero(split);is_tex=texture_ex[ix]&~geometry_ex[ix];children,code,guard,dirs=split_fn(p[ix],maps[root[ix]],st[ix],is_tex,CUT);ok=code==0
  failed=np.flatnonzero(~ok)
  stats['cpu_cut_fallbacks']+=len(failed)
  if device=='cuda' and len(failed)>=8:
   from .resident_cuda import exact_cut_batch
   q,valid=exact_cut_batch(p[ix[failed]],maps[root[ix[failed]]],st[ix[failed]],is_tex[failed])
   children[failed[valid]]=q[valid];ok[failed[valid]]=True
   failed=failed[~valid]
  for j in failed:
   q=cpu_cut(p[ix[j]],maps[root[ix[j]]],st[ix[j]],is_tex[j])
   if q is not None:children[j]=q;ok[j]=True
  if not ok.all():leaves.append(p[ix[~ok]]);count+=int((~ok).sum());stats['numerical_stops']+=int((~ok).sum());stats['max_leaf_radius_pixels']=max(stats['max_leaf_radius_pixels'],float(rr[ix[~ok]].max()))
  stats['texture_splits']+=int((ok&is_tex).sum());stats['geometry_splits']+=int((ok&~is_tex).sum());nxt=children[ok].reshape(-1)
  if len(nxt):frontier.append(nxt)
 p=np.concatenate(leaves);p=p[np.lexsort((p['key'],p['root']))];root=p['root']
 if tex:color=np.concatenate([cached_pyramid(pyramid).colors(p[i:i+MAX_WAVE],maps[root[i:i+MAX_WAVE]]) for i in range(0,len(p),MAX_WAVE)])
 else:color=np.broadcast_to(const,(len(p),3)).copy()
 return p,color

def refine(loc,uv,a,mean,cov,base,basis,rho0,vm,projection,display,pyramid,rgb,const,stats,device='cuda'):
 initial=root_leaves(loc,a,mean,cov);maps=mapping(loc,uv)
 if device=='cuda':
  from .resident_cuda import resident_refine,COMPACT_DTYPE
  settings=SimpleNamespace(rmax=RMAX,rmin=RMIN,min_area=MIN_PIXEL_AREA,min_uv=UV_MIN_PIXELS,
      rms2=RMS**2,radius_factor=3*SIGMA/np.sqrt(12.),min_child=CUT.min_child_fraction,aspect=CUT.aspect_guard,
      max_depth=MAX_DEPTH,max_wave=MAX_WAVE)
  out,pending=resident_refine(initial,maps,base,basis,rho0,vm,projection,display,pyramid,const,settings,stats)
  if len(pending):
   p,color=_refine_host(pending,maps,base,basis,rho0,vm,projection,display,pyramid,rgb,const,stats,device)
   extra=np.empty(len(p),COMPACT_DTYPE)
   for k in ('root','key','moment'):extra[k]=p[k]
   extra['rgb']=color
   out=np.concatenate((out,extra))
  out=out[np.lexsort((out['key'],out['root']))];root=out['root'];m=out['moment'];color=out['rgb']
 else:
  p,color=_refine_host(initial,maps,base,basis,rho0,vm,projection,display,pyramid,rgb,const,stats,device)
  root=p['root'];m=p['moment']
 area=np.bincount(root,weights=m[:,0],minlength=len(a));assert np.allclose(area,a,rtol=1e-7,atol=0)
 return root,m[:,1:3],CudaGeometry._cov(m),color,m[:,0]

def initialize(source,output,detail=1.,width=1280,fov=70.,prepass=None,device='cuda'):
 if device=='cpu':
  from .local_cpu import CpuFrameCache,cpu_direct_colors
  frame_cache=CpuFrameCache;direct_colors=cpu_direct_colors;ray_device='cpu'
 elif device=='cuda':
  frame_cache=CudaFrameCache;direct_colors=cuda_direct_colors;ray_device='cuda:0'
 else:raise ValueError('device must be cpu or cuda')
 detail=float(detail)
 if not np.isfinite(detail) or detail<=0:raise ValueError('detail must be positive and finite')
 if not np.isfinite(width) or width<=0 or not np.isfinite(fov) or not 0<fov<180:raise ValueError('width must be positive; horizontal fov must be in (0, 180)')
 filtered=True;mode='local_observation';source=Path(source).expanduser().resolve(strict=True);output=Path(output).expanduser().resolve();
 if output.exists():raise FileExistsError(output)
 output.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter();before=digest(source)
 stats={k:0 for k in ('waves','texture_queries','cpu_texture_queries','texture_splits','geometry_splits','cpu_cut_fallbacks','numerical_stops','depth_stops','max_leaf_radius_pixels','mip_filtered_roots')};mip_hist={}
 with tempfile.TemporaryDirectory(prefix=f'.{output.name}.local-observation-',dir=output.parent) as tmp:
  work=Path(tmp);stage=work/'model';stage.mkdir();t0=time.perf_counter();tri,uv,groups,images,geo=extract_geometry(source,stage/'surface_metadata');geometry_hash=digest(stage/'surface_metadata/triangles.npy');cache=frame_cache(tri);extract_seconds=time.perf_counter()-t0
  if prepass is None:
   field,prep=estimate(tri,groups,device=ray_device);prep['geometry_sha256']=geometry_hash
  else:
   pref=Path(prepass);prep=json.load(open(pref/'observation_report.json'));assert prep['geometry_sha256']==geometry_hash;loaded=np.load(pref/'observation_field.npz');field={k:loaded[k] for k in loaded.files}
  projection=ObservationField(field['keys'],field['anchors'],field['offsets'],field['anchor_distance'],field['support'],detail=detail,width=width,fov=fov);rho0=projection.focal*detail/field['face_distance'];vm=field['face_object'];assert len(tri)==len(rho0)==len(vm);area_px=.5*cache.frames['area']*rho0**2
  np.savez(stage/'observation_field.npz',**field);(stage/'observation_report.json').write_text(json.dumps(prep,indent=2)+chr(10))
  tc=TextureCache(load_texture,boundary_level=3,native=True,cuda_pyramid=(device=="cuda"));mc=MipCache(device);paths=[work/f for f in ('rows.bin','faces.bin','bary.bin','boundary.bin')];count=0;area=0.;kept=0;retained_area=0.;t0=time.perf_counter()
  keep=face_uniform(np.arange(len(tri),dtype=np.uint64),0)<np.minimum(1.,area_px/FACE_PIXEL_AREA)
  with ExitStack() as es:
   streams=[es.enter_context(p.open('wb',buffering=1024*1024)) for p in paths];pack=PackBuffer(cache,streams,SIGMA,.99,True)
   for gi,(g,im) in enumerate(zip(groups,images,strict=True)):
    first,last=g['faces'];const=srgb_to_linear(np.array(g['color'],np.float64)).clip(0,1);rgb0=None
    if im is not None:rgb0,_=tc.get(im);mc.reset(im,rgb0)
    for lo in range(first,last,CHUNK):
     hi=min(last,lo+CHUNK);loc,basis,_,a,mean,cov=cache.get(lo,hi);area+=float(a.sum());ids0=np.flatnonzero(keep[lo:hi]);kept+=len(ids0)
     if not len(ids0):continue
     loc,basis,a,mean,cov,u,base,rho,mask=(x[ids0] for x in (loc,basis,a,mean,cov,uv[lo:hi],tri[lo:hi,0].astype(np.float64),rho0[lo:hi],vm[lo:hi]));retained_area+=float(a.sum());rr=radius(cov,rho)
     lev=mip_levels(loc,u,rho,rgb0) if filtered and rgb0 is not None else np.zeros(len(a),np.int32)
     if im is not None:
      for l,n in zip(*np.unique(lev,return_counts=True)):mip_hist[str(l)]=mip_hist.get(str(l),0)+int(n)
      stats['mip_filtered_roots']+=int((lev>0).sum())
     src=[];mp=[];cp=[];colp=[];ap=[]
     for l in np.unique(lev):
      sub=np.flatnonzero(lev==l);rgb=pyr=display=None
      if im is not None:rgb=mc.level(int(l))
      forced=rr[sub]>RMAX;texture_possible=(rr[sub]>RMIN)&(a[sub]*rho[sub]**2>MIN_PIXEL_AREA)&(np.max(np.ptp(u[sub],axis=1)*np.array(rgb.shape[:2][::-1]),axis=1)>UV_MIN_PIXELS) if im is not None else np.zeros(len(sub),bool)
      split=forced|texture_possible
      if split.any():
       if im is not None:rgb,pyr,display=mc.pair(int(l))
       k=sub[split];root,m,C,col,A=refine(loc[k],u[k],a[k],mean[k],cov[k],base[k],basis[k],rho[k],mask[k],projection,display,pyr,rgb,const,stats,device=device);src.append(k[root]);mp.append(m);cp.append(C);colp.append(col);ap.append(A)
      if (~split).any():
       k=sub[~split];col0=((mc.color(int(l)).device().direct(u[k]) if device=='cuda' else direct_colors(u[k],rgb)) if rgb is not None and len(k)>=2048 else _direct_colors(rgb,u[k],const));src.append(k);mp.append(mean[k]);cp.append(cov[k]);colp.append(col0);ap.append(a[k]);stats['max_leaf_radius_pixels']=max(stats['max_leaf_radius_pixels'],float(rr[k].max()))
     src=np.concatenate(src);mp,cp,colp,ap=map(np.concatenate,(mp,cp,colp,ap));order=np.argsort(src,kind='stable');pack.append((lo+ids0[src[order]]).astype(np.int32),mp[order],cp[order],colp[order],ap[order]);count+=len(src)
    mc.trim()
    if gi%100==0 or gi+1==len(groups):print(mode,f'{last:,}/{len(tri):,} faces; {count:,} points; {stats["geometry_splits"]:,} geometry; {stats["texture_splits"]:,} texture',flush=True)
   pack.flush();assert pack.total==count
  partition_seconds=time.perf_counter()-t0;assert count==kept+stats['geometry_splits']+stats['texture_splits'];t0=time.perf_counter();md=stage/'surface_metadata';ply=_write_ply_header(stage/'model.ply',count);face=open_memmap(md/'face.npy',mode='w+',dtype=np.int32,shape=(count,));bary=open_memmap(md/'barycentric.npy',mode='w+',dtype=np.float64,shape=(count,2));boundary=open_memmap(md/'boundary.npy',mode='w+',dtype=np.bool_,shape=(count,))
  for p,(dtype,sh),dest in zip(paths,[(DTYPE,(count,)),(np.int32,(count,)),(np.float64,(count,2)),(np.bool_,(count,))],(ply,face,bary,boundary),strict=True):
   arr=np.memmap(p,dtype=dtype,mode='r',shape=sh)
   for i in range(0,count,131072):dest[i:i+131072]=arr[i:i+131072]
   dest.flush();del arr
  del dest,ply,face,bary,boundary;h=digest(stage/'model.ply');assert digest(source)==before
  report=dict(status='complete',method=mode,version=VERSION,device=device,source=str(source),source_sha256=before,model_sha256=h,triangles=len(tri),source_geometry=geo,gaussians=count,sampled_faces=kept,surface_area_world_units_squared=area,retained_surface_area_world_units_squared=retained_area,texture_rms=RMS,max_projected_3sigma_radius_pixels=RMAX,min_texture_3sigma_radius_pixels=RMIN,min_texture_projected_area_pixels=MIN_PIXEL_AREA,face_sampling_pixel_area=FACE_PIXEL_AREA,texture_filter='local observation-rate isotropic mipmap',detail=detail,observation_distance_scale=1./detail,reference_width=width,reference_horizontal_fov=fov,reference_focal_pixels=projection.focal,observation_distance_percentiles=prep['area_weighted_distance_percentiles'],camera_input=False,model_point_limit=None,mip_histogram=mip_hist,sigma_factor=SIGMA,opacity=.99,statistics=stats,prepass=prep,timings_seconds=dict(geometry_extract_and_frames=extract_seconds,observation_estimation=prep['seconds'],partition_texture_and_pack=partition_seconds,finalize_and_hash=time.perf_counter()-t0,total=time.perf_counter()-start+(prep['seconds'] if prepass is not None else 0.)),implementation_sha256=digest(Path(__file__)))
  (stage/'report.json').write_text(json.dumps(report,indent=2)+chr(10));stage.rename(output)
 print(json.dumps(report),flush=True);return report
