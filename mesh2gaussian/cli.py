"""Convert a textured Blender mesh into 3D Gaussians with TexMesh2GS."""
import argparse,json
from . import __version__
from pathlib import Path
from .texture_partition_covariance import initialize_mesh2gaussian,VERSION

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path,help='Textured Blender scene')
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto',
                   help='auto: use CUDA when available; cpu: no CUDA dependency; cuda: require CUDA')
    p.add_argument('--version',action='version',version=f'TexMesh2GS {__version__} ({VERSION})')
    a=p.parse_args()
    r=initialize_mesh2gaussian(a.scene,a.output_dir,device=a.device)
    print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
