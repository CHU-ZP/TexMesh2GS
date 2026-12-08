"""Convert a textured Blender mesh into 3D Gaussians with TexMesh2GS."""
import argparse
import json
import math
from pathlib import Path

from . import (
    __version__, VERSION, LOCAL_OBSERVATION_VERSION,
    initialize_mesh2gaussian, initialize_local_observation,
)


def _main(default_method):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene', type=Path, help='Textured Blender scene')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--method', choices=('local-observation', 'covariance-exact'),
                   default=default_method)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                   help='Local observation requires CUDA; covariance-exact also supports CPU')
    detail = p.add_mutually_exclusive_group()
    detail.add_argument('--detail', type=float, help='Relative detail: 2 halves the observation distance')
    detail.add_argument('--distance-scale', type=float, help='Multiply the estimated observation distance')
    p.add_argument('--width', type=int, help='Reference image width for local observation (default 1280)')
    p.add_argument('--fov', type=float, help='Reference horizontal field of view (default 70 degrees)')
    p.add_argument('--version', action='version',
                   version=f'TexMesh2GS {__version__} ({LOCAL_OBSERVATION_VERSION}; {VERSION})')
    a = p.parse_args()
    if a.method == 'local-observation':
        if a.device == 'cpu':
            p.error('local-observation requires CUDA; use --method covariance-exact for CPU')
        if a.distance_scale is not None and (not math.isfinite(a.distance_scale) or a.distance_scale <= 0):
            p.error('--distance-scale must be positive and finite')
        q = 1/a.distance_scale if a.distance_scale is not None else (
            1.0 if a.detail is None else a.detail)
        r = initialize_local_observation(
            a.scene, a.output_dir, device=a.device, detail=q,
            width=1280 if a.width is None else a.width,
            fov=70.0 if a.fov is None else a.fov)
    else:
        if any(v is not None for v in (a.detail, a.distance_scale, a.width, a.fov)):
            p.error('detail, distance-scale, width and fov require --method local-observation')
        r = initialize_mesh2gaussian(a.scene, a.output_dir, device=a.device)
    print(json.dumps(r, indent=2, ensure_ascii=False))


def main():
    """Preserve the v1.1 entry point and its CPU/CUDA backend selection."""
    _main('covariance-exact')


def local_main():
    """Run the v1.2 local-observation method by default."""
    _main('local-observation')


if __name__ == '__main__':
    main()
