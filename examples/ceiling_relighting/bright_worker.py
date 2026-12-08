"""Exact per-Gaussian ceiling illumination and PBR-to-SH, bounded GPU chunks."""
from pathlib import Path
import sys,json,time,math,hashlib
import numpy as np,warp as wp
from mesh2gaussian.pbr_bundle import _load_sh0
from mesh2gaussian.pbr_transfer import TransferTable,TransferEvaluator
from mesh2gaussian.io import SH_C0
from lighting_transport import Lights
root=Path(__file__).resolve().parent
scene=sys.argv[1];part,workers=map(int,sys.argv[2:4]);d=root/scene;b=d/"pbr";start=time.perf_counter()
manifest=json.loads((b/"manifest.json").read_text());rig=json.loads((d/"lighting.json").read_text())
rows=_load_sh0(b/"base_model.ply");mat=np.load(b/"materials.npy",mmap_mode="r")
assert len(rows)==len(mat)==manifest["count"]
step=1048576
tri=np.load(b/"surface_metadata/triangles.npy",mmap_mode="r")
wp.init();lights=Lights(tri,rig,4)
table=TransferTable.load(b/"transfer.npz");ev=TransferEvaluator(table,None,"cuda")
assert table.degree_out==3 and table.degree_in==3
parity=np.repeat([1,-1,1,-1],[1,3,5,7])
out=d/"parts";out.mkdir(exist_ok=True)
for j,lo in enumerate(range(0,len(rows),step)):
 if j%workers!=part:continue
 hi=min(lo+step,len(rows));n=hi-lo;name=f"part_{j:04d}"
 rec=out/(name+".json");ip=out/(name+"_incident.npy");pp=out/(name+"_ply.bin")
 if rec.exists() and ip.exists() and pp.exists() and pp.stat().st_size==n*62*4:
  continue
 t=time.perf_counter();base=np.array(rows[lo:hi],copy=True).view(np.float32).reshape(n,17)
 p=base[:,:3].copy();incident=lights.project(p);project_seconds=time.perf_counter()-t
 block=np.empty((n,62),dtype="<f4");block[:,:9]=base[:,:9];block[:,54:]=base[:,9:]
 t=time.perf_counter()
 for k in range(0,n,32768):
  z=min(k+32768,n);a=mat[lo+k:lo+z]
  local=lights.coefficients(incident[k:z])
  coeff=ev(a["base_color"],a["metallic"],a["roughness"],a["normal"],incident=local)
  coeff*=parity[None,:,None];coeff[:,0,:]-=.5/SH_C0
  block[k:z,6:9]=coeff[:,0,:]
  block[k:z,9:54]=coeff[:,1:,:].transpose(0,2,1).reshape(-1,45)
 assert np.array_equal(block[:,:6],base[:,:6]) and np.array_equal(block[:,54:],base[:,9:])
 assert np.isfinite(block).all() and np.isfinite(incident).all()
 transfer_seconds=time.perf_counter()-t
 tmp=out/("."+name+"_incident.npy");np.save(tmp,incident);tmp.rename(ip)
 tmp=out/("."+name+"_ply.bin");block.tofile(tmp);tmp.rename(pp)
 rec.write_text(json.dumps(dict(part=j,lo=lo,hi=hi,count=n,projection_seconds=project_seconds,transfer_seconds=transfer_seconds,
        total_seconds=time.perf_counter()-t+project_seconds,geometry_bitwise_identical=True,
        incident_dc_quantiles=np.quantile(incident[:,0],[0,.5,.9,.99,1]).tolist()),indent=2)+"\n")
 print(scene,name,"points",n,"projection",round(project_seconds,2),"transfer",round(transfer_seconds,2),"elapsed",round(time.perf_counter()-start,2),flush=True)
(out/f"worker_{part}.json").write_text(json.dumps(dict(part=part,workers=workers,seconds=time.perf_counter()-start),indent=2)+"\n")
