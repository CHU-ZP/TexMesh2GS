import json
import sys
from pathlib import Path

import numpy as np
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
    {'width': 0}, {'fov': 180}, {'scene_extent': -1}, {'scene_extent': float('nan')},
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


def test_grouped_interpolation_matches_object_lookup():
    from mesh2gaussian.observation_field import ObservationField

    rng = np.random.default_rng(831)
    field = ObservationField([20, 5], rng.random((8, 3)), [0, 1, 8], np.arange(1., 9.), [2., 3.])
    world = rng.random((131080, 3))
    ids = np.full(len(world), 5)
    ids[[1, 42]] = 20
    events = []
    result = field.sample(world, ids, groups=[(k, np.flatnonzero(ids == k)) for k in [20, 5]],
                          progress=lambda *args: events.append(args))
    np.testing.assert_array_equal(result, field.sample(world, ids))
    assert [e[1] for e in events] == [2, 131074, len(ids)]


def test_recover_only_entirely_missed_meshes():
    from mesh2gaussian.observation_field import ObservationField
    from mesh2gaussian.local_observation import recover_objects

    tri = np.repeat([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]], 4, axis=0)
    groups = [dict(object_index=key, faces=[i, i + 1]) for i, key in enumerate([4, 7, 4, 7])]
    projection = ObservationField([4, 7], np.zeros((2, 3)), [0, 1, 2], [80., 90.], [2., 2.])
    field = dict(face_distance=np.array([80., 90., 80., 90.]))
    rho = projection.focal / field["face_distance"]
    keep = np.array([False, False, True, False])
    area = rho ** 2 / 2
    assert recover_objects(keep, tri, groups, field, projection, rho, area) == 1
    np.testing.assert_array_equal(keep, [False, True, True, True])
    np.testing.assert_allclose(projection.distance, [80., np.sqrt(8)])
    np.testing.assert_allclose(rho, projection.focal / np.array([80., np.sqrt(8)] * 2))
    np.testing.assert_allclose(area, rho ** 2 / 2)
