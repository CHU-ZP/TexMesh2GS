"""Assemble the exact SH PLY and input illumination with full geometry verification."""
from pathlib import Path
import sys,json,time,hashlib,shutil
import numpy as np
from numpy.lib.format import open_memmap
from mesh2gaussian.pbr_bundle import _load_sh0
from mesh2gaussian.io import ATTRIBUTES,digest
root=Path(__file__).resolve().parent;scene=sys.argv[1];d=root/scene;b=d/"pbr"
start=time.perf_counter();m=json.loads((b/"manifest.json").read_text());rows=_load_sh0(b/"base_model.ply");n=len(rows)
step=1048576;parts=d/"parts";records=[]
keys=ATTRIBUTES[:9]+[f"f_rest_{j}" for j in range(45)]+ATTRIBUTES[9:]
header=("ply\nformat binary_little_endian 1.0\n"+f"element vertex {n}\n"+"".join(f"property float {k}\n" for k in keys)+"end_header\n").encode()
dest=d/"model_lit_bright.ply";tmp=d/".model_lit_bright.ply"
assert not dest.exists()
inc=open_memmap(d/".incident_exact_sh.npy",mode="w+",dtype=np.float32,shape=(n,16))
t=time.perf_counter()
with tmp.open("wb",buffering=16*1024**2) as f:
 f.write(header)
 for j,lo in enumerate(range(0,n,step)):
  hi=min(lo+step,n);name=f"part_{j:04d}"
  a=np.load(parts/(name+"_incident.npy"),mmap_mode="r");p=np.memmap(parts/(name+"_ply.bin"),dtype="<f4",mode="r",shape=(hi-lo,62))
  base=np.array(rows[lo:hi],copy=True).view(np.float32).reshape(hi-lo,17)
  assert np.array_equal(p[:,:6],base[:,:6]) and np.array_equal(p[:,54:],base[:,9:])
  assert a.shape==(hi-lo,16)
  inc[lo:hi]=a
  f.write(memoryview(p).cast('B'))
  records.append(json.loads((parts/(name+".json")).read_text()))
  if j%8==0:print(scene,"merged",hi,n,"seconds",round(time.perf_counter()-t,2),flush=True)
inc.flush();del inc
tmp.rename(dest);(d/".incident_exact_sh.npy").rename(d/"incident_exact_sh.npy")
assert dest.stat().st_size==len(header)+n*62*4
for name in ["base_model.ply","materials.npy","transfer.npz"]:
 assert digest(b/name)==m["files_sha256"][name],name
report=dict(scene=scene,count=n,new_model=str(dest),model_sha256=digest(dest),incident_sha256=digest(d/"incident_exact_sh.npy"),
 old_model_sha256=m["model_sha256"],materials_sha256=m["files_sha256"]["materials.npy"],transfer_sha256=m["files_sha256"]["transfer.npz"],
 projection=m["backface"],geometry_bitwise_identical=True,material_and_transfer_hashes_verified=True,
 workers=[json.loads(x.read_text()) for x in sorted(parts.glob("worker_*.json"))],
 summed_projection_seconds=sum(x["projection_seconds"] for x in records),summed_transfer_seconds=sum(x["transfer_seconds"] for x in records),
 merge_and_verify_seconds=time.perf_counter()-start,parts=records)
(d/"relight_report.json").write_text(json.dumps(report,indent=2)+"\n")
print(scene,"complete",report["merge_and_verify_seconds"],report["model_sha256"],flush=True)
