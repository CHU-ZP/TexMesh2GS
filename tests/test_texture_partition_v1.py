import json
from pathlib import Path
import pytest
import mesh2gaussian.texture_partition_v1 as v1

def test_cpu_selection_never_probes_cuda(monkeypatch):
    def nope():raise AssertionError('CPU selection must not probe CUDA')
    monkeypatch.setattr(v1,'probe_cuda',nope)
    assert v1.resolve_backend('cpu').device=='cpu'

def test_auto_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    assert v1.resolve_backend('auto').device=='cpu'
    with pytest.raises(RuntimeError,match='CUDA explicitly requested'):
        v1.resolve_backend('cuda')

def test_canonical_profiles_and_configuration():
    p=Path(__file__).resolve().parents[1]/'configs/mesh2gaussian_texture_partition_v1.json'
    c=json.loads(p.read_text())
    assert c['version']==v1.VERSION and c['algorithm']==v1.ALGORITHM
    assert c['cpu_acceleration']==v1.CPU_ACCELERATION and c['cuda_acceleration']==v1.CUDA_ACCELERATION
    assert all(v1.CUDA_ACCELERATION[k] for k in ('cuda_geometry','cuda_leaf_colors','cuda_texture_queries',
        'cuda_pyramid','bulk_leaf_assembly','buffered_writes','cuda_direct_sampling','cuda_frames_pack'))
    assert all(not v for k,v in v1.CPU_ACCELERATION.items() if k.startswith('cuda_'))
    assert v1.CPU_ACCELERATION['native_texture'] and v1.CPU_ACCELERATION['native_geometry']
    assert v1.CPU_ACCELERATION['certified_leaf_quadrature'] and v1.CPU_ACCELERATION['buffered_writes']

def test_requested_backend_selects_fixed_algorithm(monkeypatch,tmp_path):
    monkeypatch.setattr(v1,'probe_cuda',lambda:(True,'available',1,'sm_80'))
    monkeypatch.setattr(v1,'prepare_cuda',lambda b:None)
    monkeypatch.setattr(v1,'initialize_texture_partition',lambda s,o,**kw:kw)
    cpu=v1.initialize_mesh2gaussian('input.blend',tmp_path/'cpu',device='cpu')
    cuda=v1.initialize_mesh2gaussian('input.blend',tmp_path/'cuda')
    assert cpu['initializer_profile']['device']=='cpu'
    assert cuda['initializer_profile']['device']=='cuda'
    for k,val in v1.ALGORITHM.items():assert cpu[k]==cuda[k]==val
    for k,val in v1.CPU_ACCELERATION.items():assert cpu[k]==val
    for k,val in v1.CUDA_ACCELERATION.items():assert cuda[k]==val

def test_auto_cuda_setup_failure_uses_cpu(monkeypatch,tmp_path):
    monkeypatch.setattr(v1,'probe_cuda',lambda:(True,'available',1,'sm_80'))
    def fail(b):raise RuntimeError('compiler failure')
    monkeypatch.setattr(v1,'prepare_cuda',fail)
    monkeypatch.setattr(v1,'initialize_texture_partition',lambda s,o,**kw:kw)
    r=v1.initialize_mesh2gaussian('input.blend',tmp_path/'auto')
    assert r['initializer_profile']['device']=='cpu' and r['initializer_profile']['requested_device']=='auto'
    with pytest.raises(RuntimeError,match='compiler failure'):
        v1.initialize_mesh2gaussian('input.blend',tmp_path/'cuda',device='cuda')

def test_auto_cuda_runtime_failure_uses_cpu(monkeypatch,tmp_path):
    monkeypatch.setattr(v1,'probe_cuda',lambda:(True,'available',1,'sm_80'))
    monkeypatch.setattr(v1,'prepare_cuda',lambda b:None)
    def run(s,o,**kw):
        if kw['cuda_geometry']:raise RuntimeError('CUDA geometry: device failure')
        return kw
    monkeypatch.setattr(v1,'initialize_texture_partition',run)
    r=v1.initialize_mesh2gaussian('input.blend',tmp_path/'auto')
    assert r['initializer_profile']['device']=='cpu' and 'CPU fallback' in r['initializer_profile']['device_reason']
    with pytest.raises(RuntimeError,match='CUDA geometry'):
        v1.initialize_mesh2gaussian('input.blend',tmp_path/'cuda',device='cuda')
