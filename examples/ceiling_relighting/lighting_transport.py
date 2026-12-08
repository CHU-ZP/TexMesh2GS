"""Shadowed rectangular emitters: project their local incident radiance to SH3."""
from pathlib import Path
import math,json,time,sys
import numpy as np
import warp as wp

Vec16=wp.types.vector(length=16,dtype=wp.float32)
@wp.func
def sh16(d:wp.vec3)->Vec16:
 x=d[0];y=d[1];z=d[2];xx=x*x;yy=y*y;zz=z*z
 return Vec16(0.28209479177387814,
              -0.4886025119029199*y,0.4886025119029199*z,-0.4886025119029199*x,
              1.0925484305920792*x*y,-1.0925484305920792*y*z,0.31539156525252005*(2.0*zz-xx-yy),
              -1.0925484305920792*x*z,0.5462742152960396*(xx-yy),
              -0.5900435899266435*y*(3.0*xx-yy),2.890611442640554*x*y*z,
              -0.4570457994644658*y*(4.0*zz-xx-yy),0.3731763325901154*z*(2.0*zz-3.0*xx-3.0*yy),
              -0.4570457994644658*x*(4.0*zz-xx-yy),1.445305721320277*z*(xx-yy),
              -0.5900435899266435*x*(xx-3.0*yy))

@wp.func
def corner_angle(x:float,y:float,z:float)->float:
 return wp.atan2(x*y,z*wp.sqrt(x*x+y*y+z*z))

@wp.func
def solid_angle(delta:wp.vec3,half:wp.vec2)->float:
 x0=delta[0]-half[0];x1=delta[0]+half[0]
 y0=delta[1]-half[1];y1=delta[1]+half[1];z=delta[2]
 # Integral of dA*cos(theta)/distance^2 over the entire subrectangle.
 return wp.max(0.0,corner_angle(x1,y1,z)-corner_angle(x0,y1,z)-corner_angle(x1,y0,z)+corner_angle(x0,y0,z))

@wp.func
def visible_weight(mesh:wp.uint64,p:wp.vec3,q:wp.vec3,h:wp.vec2,radiance:float)->float:
 delta=q-p
 if delta[2]<=0.0001:return 0.0
 dist=wp.length(delta);d=delta/dist
 # The emitting patch is always in front of the downward-facing panel.
 # Start the ray just beyond the receiving surface and stop before the emitter.
 eps=wp.min(0.0007,dist*0.01)
 if dist>2.0*eps:
  hit=wp.mesh_query_ray(mesh,p+d*eps,d,dist-2.0*eps)
  if hit.result:return 0.0
 return radiance*solid_angle(delta,h)

@wp.kernel
def project_kernel(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),light:wp.array(dtype=wp.vec3),
                   half:wp.array(dtype=wp.vec2),power:wp.array(dtype=float),num:int,out:wp.array(dtype=Vec16)):
 i=wp.tid();p=points[i];a=Vec16(0.0)
 for j in range(num):
  w=visible_weight(mesh,p,light[j],half[j],power[j])
  if w>0.0:
   a+=sh16(wp.normalize(light[j]-p))*w
 out[i]=a

@wp.func
def ggx(color:wp.vec3,m:float,r:float,n:wp.vec3,v:wp.vec3,l:wp.vec3)->wp.vec3:
 nv=wp.max(wp.dot(n,v),0.00001);nl=wp.dot(n,l)
 if nl<=0.0:return wp.vec3(0.0)
 h=wp.normalize(v+l);nh=wp.max(wp.dot(n,h),0.0);vh=wp.clamp(wp.dot(v,h),0.0,1.0)
 a=wp.max(r,0.02);a2=a*a*a*a
 denom=1.0+(a2-1.0)*nh*nh;D=a2/(3.141592653589793*denom*denom)
 gg=nl*wp.sqrt(a2+(1.0-a2)*nv*nv)+nv*wp.sqrt(a2+(1.0-a2)*nl*nl)
 spec=D/wp.max(2.0*gg,1.0e-12)
 q=1.0-vh;q2=q*q;s=q2*q2*q;fd=0.04+0.96*s
 fm=wp.vec3(s)+color*(1.0-s)
 return ((color*((1.0-fd)/3.141592653589793)+wp.vec3(fd*spec))*(1.0-m)+fm*(m*spec))*nl

@wp.kernel
def direct_kernel(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),normal:wp.array(dtype=wp.vec3),
                  view:wp.array(dtype=wp.vec3),base:wp.array(dtype=wp.vec3),
                  metallic:wp.array(dtype=float),roughness:wp.array(dtype=float),
                  light:wp.array(dtype=wp.vec3),half:wp.array(dtype=wp.vec2),power:wp.array(dtype=float),
                  num:int,out:wp.array(dtype=wp.vec3)):
 i=wp.tid();p=points[i];n=wp.normalize(normal[i]);v=wp.normalize(view[i])
 if wp.dot(n,v)<0.0:v=v-2.0*wp.dot(n,v)*n
 c=wp.vec3(0.0)
 for j in range(num):
  d=wp.normalize(light[j]-p)
  if wp.dot(n,d)>0.0:
   w=visible_weight(mesh,p,light[j],half[j],power[j])
   if w>0.0:c+=ggx(base[i],metallic[i],roughness[i],n,v,d)*w
 out[i]=c

@wp.kernel
def hits(mesh:wp.uint64, origin:wp.vec3, directions:wp.array(dtype=wp.vec3),far:float,
         ids:wp.array(dtype=wp.int32), bary:wp.array(dtype=wp.vec2)):
 i=wp.tid()
 hit=wp.mesh_query_ray(mesh,origin,directions[i],far)
 if hit.result:
  ids[i]=hit.face;bary[i]=wp.vec2(hit.u,hit.v)
 else:
  ids[i]=-1;bary[i]=wp.vec2(0.,0.)

class Lights:
 def __init__(self,tri,rig,sub=4,device="cuda:0"):
  self.device=device;self.rig=rig;self.sub=sub
  self.origin=(tri.min((0,1))+tri.max((0,1)))/2
  flat=(tri.reshape(-1,3)-self.origin).astype(np.float32)
  self.mesh=wp.Mesh(points=wp.array(flat,dtype=wp.vec3,device=device),
                    indices=wp.array(np.arange(len(flat),dtype=np.int32),dtype=wp.int32,device=device))
  p=[];h=[];r=[]
  for lamp in rig["panels"]:
   ctr=np.asarray(lamp["center"]);w=lamp["width"]/sub;v=lamp["height"]/sub
   for i in range(sub):
    for j in range(sub):
     p.append(ctr+[(i+.5-sub/2)*w,(j+.5-sub/2)*v,0])
     h.append([w/2,v/2]);r.append(lamp["radiance"])
  self.light=wp.array((np.asarray(p)-self.origin).astype(np.float32),dtype=wp.vec3,device=device)
  self.half=wp.array(np.asarray(h,np.float32),dtype=wp.vec2,device=device)
  self.power=wp.array(np.asarray(r,np.float32),dtype=wp.float32,device=device);self.num=len(r)
  self.color=np.asarray(rig["light_color_linear"],np.float32);self.ambient=np.asarray(rig["ambient_linear"],np.float32)
 def position(self,a):return wp.array((np.asarray(a)-self.origin).astype(np.float32),dtype=wp.vec3,device=self.device)
 def vector(self,a):return wp.array(np.asarray(a,np.float32),dtype=wp.vec3,device=self.device)
 def scalar(self,a):return wp.array(np.asarray(a,np.float32),dtype=wp.float32,device=self.device)
 def project(self,points,batch=65536):
  out=np.empty((len(points),16),np.float32)
  t=time.perf_counter()
  for lo in range(0,len(points),batch):
   hi=min(lo+batch,len(points));result=wp.empty(hi-lo,dtype=Vec16,device=self.device)
   wp.launch(project_kernel,hi-lo,inputs=[self.mesh.id,self.position(points[lo:hi]),self.light,self.half,self.power,self.num,result],device=self.device)
   out[lo:hi]=result.numpy()
   if hi==len(points) or (lo//batch)%10==0:print("lighting",hi,len(points),"seconds",round(time.perf_counter()-t,2),flush=True)
  return out
 def coefficients(self,scalar):
  a=np.asarray(scalar,dtype=np.float32)[...,None]*self.color[None,None,:]
  a[:,0,:]+=self.ambient[None,:]*math.sqrt(4*math.pi)
  return a
 def direct(self,p,n,v,c,m,r,batch=65536):
  out=np.empty((len(p),3),np.float32)
  for lo in range(0,len(p),batch):
   sl=slice(lo,min(lo+batch,len(p)));res=wp.empty(len(p[sl]),dtype=wp.vec3,device=self.device)
   wp.launch(direct_kernel,len(p[sl]),inputs=[self.mesh.id,self.position(p[sl]),self.vector(n[sl]),self.vector(v[sl]),
       self.vector(c[sl]),self.scalar(m[sl]),self.scalar(r[sl]),self.light,self.half,self.power,self.num,res],device=self.device)
   out[sl]=res.numpy()*self.color
  return out

def main():
 root=Path(__file__).resolve().parent;scene=sys.argv[1];out=root/scene
 rig=json.loads((out/"lighting.json").read_text())
 sub=int(sys.argv[2]) if len(sys.argv)>2 else 4
 md=out/"pbr/surface_metadata";tri=np.load(md/"triangles.npy",mmap_mode="r")
 points=np.load(out/"anchor_positions.npy",mmap_mode="r")
 wp.init();tick=time.perf_counter();light=Lights(tri,rig,sub)
 c=light.project(points);assert np.isfinite(c).all()
 np.save(out/"incident_anchor_sh.npy",c)
 from mesh2gaussian.pbr_bundle import _load_sh0
 rows=_load_sh0(out/"pbr/base_model.ply");ids=np.load(out/"anchor_index.npy",mmap_mode="r")
 rng=np.random.default_rng(7);index=rng.choice(len(rows),min(8192,len(rows)),replace=False)
 sample=np.column_stack([rows[k][index] for k in "xyz"])
 exact=light.project(sample)
 approx=c[ids[index]]
 delta=exact-approx
 report=dict(anchors=len(points),gaussians=len(rows),panels=len(rig["panels"]),samples_per_panel=sub*sub,
      projection_seconds=time.perf_counter()-tick,anchor_validation=dict(count=len(sample),
      rmse=float(np.sqrt(np.mean(delta**2))),relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(exact)),
      max_position_error=float(np.linalg.norm(points[ids[index]]-sample,axis=1).max())),
      incident_dc_quantiles=np.quantile(c[:,0],[0,.1,.5,.9,.99,1]).tolist(),
      lighting="one-sided area light, exact subrectangle solid angle, shadow rays, constant ambient")
 (out/"incident_report.json").write_text(json.dumps(report,indent=2)+"\n");print(scene,report,flush=True)
if __name__=="__main__":main()
