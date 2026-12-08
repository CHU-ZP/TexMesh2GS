"""Convert a textured Blender mesh into 3D Gaussians with TexMesh2GS."""
import argparse
import json
import math
from pathlib import Path

from . import __version__, VERSION, initialize_local_observation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene', type=Path, help='Textured Blender scene')
    p.add_argument('--output-dir', required=True, type=Path)
    # Keep the former explicit latest-method spelling working.
    p.add_argument('--method', choices=('local-observation',), default='local-observation', help=argparse.SUPPRESS)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                   help='auto prefers CUDA, otherwise CPU; both use the same algorithm')
    detail = p.add_mutually_exclusive_group()
    detail.add_argument('--detail', type=float, help='Relative detail: 2 halves the observation distance')
    detail.add_argument('--distance-scale', type=float, help='Multiply the estimated observation distance')
    p.add_argument('--width', type=int, default=1280, help='Reference image width (default 1280)')
    p.add_argument('--fov', type=float, default=70., help='Reference horizontal field of view (default 70 degrees)')
    p.add_argument('--version', action='version', version=f'TexMesh2GS {__version__} ({VERSION})')
    a = p.parse_args()
    if a.distance_scale is not None and (not math.isfinite(a.distance_scale) or a.distance_scale <= 0):
        p.error('--distance-scale must be positive and finite')
    q = 1/a.distance_scale if a.distance_scale is not None else (1. if a.detail is None else a.detail)
    r = initialize_local_observation(a.scene,a.output_dir,device=a.device,detail=q,width=a.width,fov=a.fov)
    print(json.dumps(r, indent=2, ensure_ascii=False))


local_main = main

if __name__ == '__main__':
    main()
