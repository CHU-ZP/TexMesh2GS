import json
from pathlib import Path
import pytest

import mesh2gaussian
import mesh2gaussian.texture_partition_covariance as covariance
from mesh2gaussian.texture_partition_v1 import Backend


def test_fixed_covariance_configuration():
    config = json.loads((Path(__file__).resolve().parents[1] /
                         'configs/texmesh2gs_covariance_exact_v1.json').read_text())
    assert mesh2gaussian.initialize_mesh2gaussian is covariance.initialize_mesh2gaussian
    assert config['version'] == mesh2gaussian.VERSION == covariance.VERSION
    assert config['algorithm'] == covariance.ALGORITHM
    assert config['cpu_acceleration'] == covariance.CPU_ACCELERATION
    assert config['cuda_acceleration'] == covariance.CUDA_ACCELERATION
    assert covariance.ALGORITHM['experiment_direction'] == 'balanced'
    assert covariance.ALGORITHM['local_texture_rms'] == 8 / 255
    assert covariance.ALGORITHM['local_texture_min_extent_ratio'] == 1e-5
    assert covariance.ALGORITHM['local_aspect_guard'] == 4.0


def test_covariance_default_for_both_backends(monkeypatch, tmp_path):
    monkeypatch.setattr(covariance, 'resolve_backend',
                        lambda d: Backend(d, 'cpu' if d == 'cpu' else 'cuda', 'test', 1, 'sm_80'))
    monkeypatch.setattr(covariance, 'prepare_cuda', lambda b: None)
    monkeypatch.setattr(covariance, 'initialize_texture_partition', lambda s, o, **kw: kw)
    cpu = covariance.initialize_mesh2gaussian('demo.blend', tmp_path/'cpu', device='cpu')
    gpu = covariance.initialize_mesh2gaussian('demo.blend', tmp_path/'cuda')
    for k, value in covariance.ALGORITHM.items():
        assert cpu[k] == gpu[k] == value
    assert cpu['initializer_profile']['device'] == 'cpu'
    assert gpu['initializer_profile']['device'] == 'cuda'
    assert all(not v for k,v in cpu.items() if k.startswith('cuda_'))
    assert gpu['cuda_local_refinement']


def test_covariance_auto_fallback_preserves_algorithm(monkeypatch, tmp_path):
    monkeypatch.setattr(covariance, 'resolve_backend', lambda d: Backend(d, 'cuda', 'test', 1, 'sm_80'))
    monkeypatch.setattr(covariance, 'prepare_cuda', lambda b: None)
    def run(s, o, **kw):
        if kw['cuda_local_refinement']:
            raise RuntimeError('CUDA local refinement: failed')
        return kw
    monkeypatch.setattr(covariance, 'initialize_texture_partition', run)
    result = covariance.initialize_mesh2gaussian('demo.blend', tmp_path/'auto')
    assert result['initializer_profile']['device'] == 'cpu'
    assert not result['cuda_local_refinement']
    assert all(result[k] == v for k, v in covariance.ALGORITHM.items())
    with pytest.raises(RuntimeError, match='CUDA local refinement'):
        covariance.initialize_mesh2gaussian('demo.blend', tmp_path/'cuda', device='cuda')
