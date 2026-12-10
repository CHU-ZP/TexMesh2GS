"""Frozen, no-training Mesh2Gaussian v1 with interchangeable CPU/CUDA backends."""
from dataclasses import dataclass
from pathlib import Path
import ctypes as ct
import os
import shutil
import subprocess

from .texture_partition import DEFAULT_SIGMA_MULTIPLIER
from .texture_partition_initialization import initialize_texture_partition

VERSION='mesh2gaussian_texture_partition_v1_20261207'
ALGORITHM={
    'split_threshold':1e-5,
    'geometry_weight':1.0,'texture_weight':1.0,'sigma_multiplier':DEFAULT_SIGMA_MULTIPLIER,
    'opacity':.99,'boundary_level':3,'max_leaf_area_ratio':1e-4,'min_face_area_ratio':3e-6,
    'normalization_alpha':.5,'face_sampling_mode':'probabilistic','face_sampling_seed':0,
    'extent_aware_area_limit':True,'extent_normalization_alpha':.5,
    'max_leaf_aspect_ratio':None,'aspect_min_extent_ratio':None,
    'defer_forced_texture':True,'geometry_multi_cut':False,
}
CPU_ACCELERATION={
    'native_texture':True,'native_geometry':True,'certified_leaf_quadrature':True,
    'partition_workers':1,'buffered_writes':True,
    'cuda_geometry':False,'cuda_leaf_colors':False,'cuda_texture_queries':False,
    'cuda_pyramid':False,'bulk_leaf_assembly':False,'cuda_direct_sampling':False,'cuda_frames_pack':False,
}
CUDA_ACCELERATION={
    **CPU_ACCELERATION,
    'cuda_geometry':True,'cuda_leaf_colors':True,'cuda_texture_queries':True,
    'cuda_pyramid':True,'bulk_leaf_assembly':True,'cuda_direct_sampling':True,'cuda_frames_pack':True,
}
@dataclass(frozen=True)
class Backend:
    requested:str
    device:str
    reason:str
    cuda_count:int=0
    cuda_arch:str|None=None
def probe_cuda():
    """Probe availability without importing Torch or compiling a kernel."""
    if os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1'):
        return False,'No visible CUDA devices',0,None
    if shutil.which(os.environ.get('NVCC','nvcc')) is None:
        return False,'CUDA compiler nvcc is unavailable',0,None
    try:
        driver = ct.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else ct.CDLL("libcuda.so.1")
        driver.cuInit.argtypes=[ct.c_uint];driver.cuInit.restype=ct.c_int
        driver.cuDeviceGetCount.argtypes=[ct.POINTER(ct.c_int)];driver.cuDeviceGetCount.restype=ct.c_int
        driver.cuDeviceGet.argtypes=[ct.POINTER(ct.c_int),ct.c_int];driver.cuDeviceGet.restype=ct.c_int
        driver.cuDeviceComputeCapability.argtypes=[ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int]
        driver.cuDeviceComputeCapability.restype=ct.c_int
        code=driver.cuInit(0)
        if code:return False,f'CUDA driver initialization returned {code}',0,None
        n=ct.c_int();code=driver.cuDeviceGetCount(ct.byref(n))
        if code or n.value<=0:return False,f'No usable CUDA device (driver code {code})',0,None
        dev=ct.c_int();ma=ct.c_int();mi=ct.c_int()
        code=driver.cuDeviceGet(ct.byref(dev),0)
        if code:return False,f'CUDA device selection returned {code}',n.value,None
        code=driver.cuDeviceComputeCapability(ct.byref(ma),ct.byref(mi),dev.value)
        if code:return False,f'CUDA architecture query returned {code}',n.value,None
        arch=os.environ.get('MESH2GS_CUDA_ARCH',f'sm_{ma.value}{mi.value}')
        return True,'CUDA is available',n.value,arch
    except (OSError,AttributeError) as exc:
        return False,f'CUDA driver unavailable: {exc}',0,None
def resolve_backend(device='auto'):
    if device not in ('auto','cpu','cuda'):raise ValueError('Device must be auto, cpu or cuda')
    if device=='cpu':return Backend(device,'cpu','CPU explicitly requested')
    ok,reason,count,arch=probe_cuda()
    if ok:return Backend(device,'cuda',reason,count,arch)
    if device=='cuda':raise RuntimeError('CUDA explicitly requested but unavailable: '+reason)
    return Backend(device,'cpu',reason,count,None)
def prepare_cuda(backend):
    # Compile/load the three independent CUDA libraries only on the CUDA path.
    os.environ.setdefault('MESH2GS_CUDA_ARCH',backend.cuda_arch)
    from .texture_cuda import library as geometry
    from .texture_query_cuda import library as query
    from .texture_pack_cuda import library as packing
    geometry();query();packing()
def _profile(backend):
    flags=CUDA_ACCELERATION if backend.device=='cuda' else CPU_ACCELERATION
    return {'version':VERSION,'requested_device':backend.requested,'device':backend.device,
            'device_reason':backend.reason,'cuda_visible_device_count':backend.cuda_count,
            'cuda_arch':backend.cuda_arch,'algorithm':dict(ALGORITHM),'acceleration':dict(flags)}
def initialize_mesh2gaussian(source,output_dir,*,device='auto'):
    """Run the fixed v1 algorithm; the only selection is the execution backend."""
    backend=resolve_backend(device)
    if backend.device=='cuda':
        try:prepare_cuda(backend)
        except (OSError,RuntimeError,subprocess.CalledProcessError) as exc:
            if device!='auto':raise
            backend=Backend(device,'cpu',f'CUDA setup failed; CPU fallback: {exc}')
    def run(b):
        flags=CUDA_ACCELERATION if b.device=='cuda' else CPU_ACCELERATION
        return initialize_texture_partition(source,output_dir,**ALGORITHM,**flags,initializer_profile=_profile(b))
    try:return run(backend)
    except RuntimeError as exc:
        # Only retry a CUDA-specific runtime failure from automatic selection.
        if device!='auto' or backend.device!='cuda' or not str(exc).startswith('CUDA ') or Path(output_dir).exists():
            raise
        return run(Backend(device,'cpu',f'CUDA execution failed; CPU fallback: {exc}'))
