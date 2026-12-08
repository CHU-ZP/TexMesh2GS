import os
import json
from pathlib import Path

import numpy as np
import pytest

BACKENDS = ['cpu'] + (['cuda'] if os.getenv('MESH2GS_TEST_CUDA') == '1' else [])


@pytest.mark.parametrize("backend", BACKENDS)
def test_local_observation_scale_and_detail(backend):
    ray_device = "cpu" if backend == "cpu" else "cuda:0"
    from mesh2gaussian.observation_field import estimate, ObservationField
    from mesh2gaussian.local_observation import refine, RMAX
    from mesh2gaussian.texture_partition import triangle_frames

    # Closed cube: no camera input or object-category assumptions.
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], np.float64)
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    tri = v[faces]
    g = [dict(object_index=0, faces=[0,len(tri)])]

    def count(t, arr, detail):
        field = ObservationField(arr['keys'], arr['anchors'], arr['offsets'],
                                 arr['anchor_distance'], arr['support'], detail=detail)
        l,b,_,a,m,C = triangle_frames(t[:1])
        rho = field.rho(t[:1].mean(1), np.zeros(1,np.int32))
        st = dict.fromkeys(('waves','texture_queries','cpu_texture_queries','texture_splits',
                           'geometry_splits','cpu_cut_fallbacks','numerical_stops',
                           'depth_stops','max_leaf_radius_pixels','mip_filtered_roots'), 0)
        out = refine(l,np.zeros((1,3,2)),a,m,C,t[:1,0],b,rho,np.zeros(1,np.int32),
                     field,None,None,None,np.array([.4,.5,.6]),st,device=backend)
        assert st['numerical_stops'] == st['depth_stops'] == 0
        assert st['max_leaf_radius_pixels'] <= RMAX + 1e-5
        return len(out[0])

    ref,_ = estimate(tri,g,device=ray_device)
    counts = []
    for scale in (.1,1.,10.):
        arr,_ = estimate(tri*scale,g,device=ray_device)
        np.testing.assert_allclose(arr['face_distance']/scale, ref['face_distance'], rtol=1e-3)
        counts.append(count(tri*scale,arr,1.))
    assert len(set(counts)) == 1
    both = np.concatenate([tri,tri+np.array([100.,0.,0.])])
    arr,_ = estimate(both,g+[dict(object_index=1,faces=[len(tri),2*len(tri)])],device=ray_device)
    np.testing.assert_allclose(arr['face_distance'][:len(tri)], ref['face_distance'], rtol=1e-3)
    assert count(tri,ref,.5) < count(tri,ref,1.) < count(tri,ref,2.)


def test_fixed_local_observation_parameters():
    from mesh2gaussian import local_observation as m
    config = json.loads((Path(__file__).resolve().parents[1] /
                         'configs/texmesh2gs_local_observation_v1.json').read_text())
    for key,value in {
        'texture_rms':m.RMS, 'max_projected_3sigma_radius_pixels':m.RMAX,
        'min_texture_3sigma_radius_pixels':m.RMIN, 'min_texture_projected_area_pixels':m.MIN_PIXEL_AREA,
        'face_sampling_pixel_area':m.FACE_PIXEL_AREA,'min_uv_span_texels':m.UV_MIN_PIXELS,
        'aspect_guard':m.ASPECT, 'min_child_fraction':m.CUT.min_child_fraction,
        'max_depth':m.MAX_DEPTH
    }.items():
        assert config[key] == value
