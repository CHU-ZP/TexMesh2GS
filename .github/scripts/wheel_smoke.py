"""Exercise the installed CLI and the mapping/SH outputs in a fresh directory."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile

import numpy as np
from plyfile import PlyData

example = Path(__file__).resolve().parents[2] / "examples/make_demo.py"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", nargs="?", type=Path, help="Save the per-Gaussian regression fixture")
parser.add_argument("--cuda", action="store_true", help="Require CUDA for both conversion and relighting")
args = parser.parse_args()
expected_device = "cuda" if args.cuda else "cpu"
with tempfile.TemporaryDirectory(prefix="mesh2gs 场景 ") as tmp:
    root = Path(tmp)
    scene = root / "demo.blend"

    def run(*args):
        subprocess.run(args, cwd=root, check=True)

    run(sys.executable, example, scene)
    run("texmesh2gs", scene, "--output-dir", "init", "--device", "cuda" if args.cuda else "auto", "--width", "320")
    run("texmesh2gs-pbr", "table", "transfer.npz", "--roughness-steps", "3",
        "--outgoing-z", "12", "--incoming-z", "16", "--incoming-phi", "32")
    run("texmesh2gs-pbr", "attach", "init", "materials", "--table", "transfer.npz")
    np.save(root / "environment.npy", np.ones((8, 16, 3)))
    run("texmesh2gs-pbr", "environment", "environment.npy", "light.json")
    run("texmesh2gs-pbr", "relight", "materials", "light.json", "lit.ply", "--device", expected_device)
    report = json.loads((root / "init/report.json").read_text(encoding="utf-8"))
    raw = PlyData.read(root / "init/model.ply", mmap=False)["vertex"].data
    lit = PlyData.read(root / "lit.ply", mmap=False)["vertex"].data
    assert len(lit) == len(raw) == report["gaussians"] > 0
    assert report["device"] == expected_device
    assert json.loads((root / "lit.ply.json").read_text(encoding="utf-8"))["device"] == expected_device
    assert len(np.load(root / "materials/surface_metadata/face.npy")) == len(raw)
    for field in raw.dtype.names:
        if not field.startswith("f_dc_"):
            np.testing.assert_array_equal(raw[field], lit[field])
    assert "f_rest_44" in lit.dtype.names
    assert all(np.isfinite(lit[name]).all() for name in lit.dtype.names)
    print(f"Verified {len(lit)} SH3 Gaussians and their source mappings.")
    if args.output:
        metadata = root / "init/surface_metadata"
        np.savez_compressed(args.output, geometry=raw, relit=lit,
                            face=np.load(metadata/"face.npy"),
                            barycentric=np.load(metadata/"barycentric.npy"),
                            boundary=np.load(metadata/"boundary.npy"))
