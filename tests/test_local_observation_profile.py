import json
import sys
from pathlib import Path

import pytest

import mesh2gaussian
from mesh2gaussian import cli


def test_version_and_no_global_budget():
    config = json.loads((Path(__file__).resolve().parents[1] /
                         'configs/texmesh2gs_local_observation_v1.json').read_text())
    assert config['version'] == mesh2gaussian.LOCAL_OBSERVATION_VERSION
    assert config['detail'] == 1.0
    assert config['model_point_limit'] is None


@pytest.mark.parametrize('kwargs', [
    {'device': 'invalid'}, {'detail': 0}, {'detail': float('nan')},
    {'width': 0}, {'fov': 180},
])
def test_reject_invalid_observation_parameters_before_cuda(kwargs):
    with pytest.raises(ValueError):
        mesh2gaussian.initialize_local_observation('demo.blend', 'output', **kwargs)


@pytest.mark.parametrize('args,detail', [([], 1.0), (['--detail','2'], 2.0),
                                          (['--distance-scale','2'], 0.5)])
def test_local_cli(monkeypatch, tmp_path, args, detail):
    calls = []
    monkeypatch.setattr(cli, 'initialize_local_observation',
                        lambda s, o, **kw: calls.append(kw) or {})
    monkeypatch.setattr(sys, 'argv', ['texmesh2gs-local', 'demo.blend',
                                      '--output-dir', str(tmp_path/'out'), *args])
    cli.local_main()
    assert calls == [dict(detail=detail, width=1280, fov=70.0, device='auto')]


def test_cpu_cli_uses_current_method(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, 'initialize_local_observation',
                        lambda s, o, **kw: calls.append(kw) or {})
    monkeypatch.setattr(sys, 'argv', ['texmesh2gs', 'demo.blend',
                                      '--output-dir', str(tmp_path/'out'), '--device', 'cpu'])
    cli.main()
    assert calls == [dict(device='cpu',detail=1.,width=1280,fov=70.)]
    assert mesh2gaussian.initialize_mesh2gaussian is mesh2gaussian.initialize_local_observation
