"""Build reusable PBR transport and relight standard TexMesh2GS Gaussians."""
import argparse
import json
from pathlib import Path

import numpy as np

from .pbr_transfer import build_table, project_environment, save_light
from .pbr_bundle import attach, relight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("table", help="Precompute the canonical BRDF transfer LUT")
    p.add_argument("output", type=Path)
    p.add_argument("--degree-in", type=int, default=3)
    p.add_argument("--degree-out", type=int, default=3)
    p.add_argument("--roughness-steps", type=int, default=65)
    p.add_argument("--outgoing-z", type=int, default=48)
    p.add_argument("--incoming-z", type=int, default=64)
    p.add_argument("--incoming-phi", type=int, default=128)
    p.add_argument("--backface", choices=("mirror-front","two-sided","front-weighted"), default="front-weighted")
    p.add_argument("--back-weight", type=float, default=.02)
    p = subs.add_parser("environment", help="Project a linear HxWx3 equirectangular .npy environment")
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--degree", type=int, default=3)
    p = subs.add_parser("attach", help="Create an independent PBR bundle from an SH0 initialization")
    p.add_argument("initialization", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--scene", type=Path)
    p.add_argument("--sage-layout", type=Path)
    p = subs.add_parser("initialize", help="Initialize Mesh geometry and create its PBR bundle")
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--sage-layout", type=Path)
    p.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    p.add_argument("--detail", type=float, default=1.)
    p = subs.add_parser("relight", help="Recompute the SH PLY from a PBR bundle and new light")
    p.add_argument("bundle", type=Path)
    p.add_argument("light", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--local-light", action="store_true", help="Light is a per-Gaussian (N,K,3) linear SH NumPy array")
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.command == "table":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        t = build_table(a.degree_in,a.degree_out,a.roughness_steps,a.outgoing_z,a.incoming_z,a.incoming_phi,a.backface,a.back_weight)
        t.save(a.output)
        result = dict(table=str(a.output), shape=t.matrices.shape)
    elif a.command == "environment":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        save_light(a.output,project_environment(np.load(a.image,allow_pickle=False),a.degree),a.degree)
        result = dict(environment=str(a.output),degree=a.degree)
    elif a.command == "attach":
        result = attach(a.initialization,a.output,a.table,source=a.scene,sage_layout=a.sage_layout)
    elif a.command == "initialize":
        from . import initialize_local_observation
        initialize_local_observation(a.scene,a.output/"initialization",device=a.device,detail=a.detail)
        result = attach(a.output/"initialization",a.output/"pbr",a.table,sage_layout=a.sage_layout)
    else:
        result = relight(a.bundle,a.light,a.output,device=a.device,chunk=a.chunk,local_light=a.local_light)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
