"""The adaptive path must preserve topology, UV seams and integrated coverage."""
import os
import numpy as np
import pytest

from mesh2gaussian.io import DTYPE, SH_C0
from mesh2gaussian.surface import Surface, SurfaceOptions, edge_splits, limit_distance

DEVICES = ["cpu"] + (["cuda"] if os.getenv("MESH2GS_TEST_CUDA") == "1" else [])


def sampler(device, *, textured=True, mask=None, split=False):
    from mesh2gaussian.local_cpu import CpuFrameCache
    from mesh2gaussian.texture_pack_cuda import CudaFrameCache
    if device == "cuda":
        from mesh2gaussian.texture_partition_v1 import resolve_backend, prepare_cuda
        prepare_cuda(resolve_backend("cuda"))
    coords = np.array([[0.,0.,0.], [.4,0.,0.], [0.,.4,0.], [.4,.4,0.]])
    indices = np.array([[0,1,2], [2,1,3]], np.int32)
    tri = coords[indices]
    uv = (tri[:, :, :2] / .4).astype(np.float32)
    groups = [dict(material="m", has_uv=textured, faces=[0,2])]
    if split:
        groups = [dict(material=key,has_uv=textured,faces=[i,i+1]) for i,key in enumerate("mn")]
    cache = (CpuFrameCache if device == "cpu" else CudaFrameCache)(tri)
    return Surface(SurfaceOptions(mask or {}),cache,np.ones(2),uv,groups),indices


@pytest.mark.parametrize("device", DEVICES)
def test_pool_adjacent_patch(device):
    s, indices = sampler(device)
    area = s.cache.frames["area"].sum()
    stats = {}
    keep = s.aggregate(indices,stats)
    assert stats["pooled_faces"] == 1
    assert np.isclose(s.cache.frames["area"][keep].sum(),area)
    np.testing.assert_array_equal(s.pooled, keep)
    rep = np.flatnonzero(keep)[0]
    # Project the covariance of both triangles about the chosen source centroid.
    tri = s.cache.triangles
    mean = tri.mean(1)
    v = tri - mean[:, None]
    delta = mean - mean[rep]
    world = ((v.transpose(0,2,1) @ v) / 12 + delta[:,:,None]*delta[:,None,:]).mean(0)
    basis = s.cache.frames["basis"][rep]
    np.testing.assert_allclose(s.cache.frames["cov"][rep],basis.T @ world @ basis,atol=1.e-14)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boundary", ["uv", "material", "disconnected", "crease"])
def test_preserve_boundaries(device,boundary):
    s, indices = sampler(device,split=boundary=="material")
    if boundary=="uv":
        s.uv[1,0,0] += .01
    if boundary=="disconnected":
        indices[1] += 4
    if boundary=="crease":
        s.cache.frames["normal"][1] = [1.,0.,0.]
    assert s.aggregate(indices,{}).all()
    np.testing.assert_array_equal(s.edges, [7,7])


@pytest.mark.parametrize("device", DEVICES)
def test_pooled_premultiplied_color(device,tmp_path):
    path = tmp_path/"alpha.npy"
    np.save(path, np.tile([1.,0.], (3,1)))
    s, indices = sampler(device,mask={"m": (1.,path)})
    keep = s.aggregate(indices,{})
    s.patch_colors(0,np.array([[[1.,0.,0.],[0.,0.,1.]]]*3))
    faces = np.flatnonzero(keep).astype(np.int32)
    rows = np.zeros(1,dtype=DTYPE)
    s.finish(rows,faces,np.full((1,2),1/3.),s.cache.frames["area"][keep])
    red = rows['f_dc_0'][0] * SH_C0 + .5
    blue = rows['f_dc_2'][0] * SH_C0 + .5
    assert red > blue > 0
    assert np.isfinite(rows.view(np.float32)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_optical_depth_and_edges(device):
    from scipy.special import spence
    s, indices = sampler(device,textured=False,mask={"m": (.5,None)})
    s.rho[:] = 100.
    assert s.aggregate(indices,{}).all()
    np.testing.assert_array_equal(s.edges, [5,6])
    rows = np.zeros(2,dtype=DTYPE)
    areas = np.array([1.,2.])
    s.finish(rows,np.arange(2,dtype=np.int32),np.full((2,2),1/3.),areas)
    opacity = 1./(1.+np.exp(-rows['opacity'].astype(float)))
    scale = np.exp(rows['scale_0']+rows['scale_1'])
    np.testing.assert_allclose(2*np.pi*scale*spence(1-opacity),np.log(2)*areas,rtol=4.e-5)
    # A leaf near only the shared diagonal doesn't require edge refinement.
    centers = np.array([[.2,.2],[.01,.2]])
    vertices = s.cache.triangles[:1,:,:2]
    marked = edge_splits(vertices,s.edges[:1],np.array([0,0]),centers,
                         np.stack([np.eye(2)*.001]*2),np.array([12.,12.]),2.25)
    np.testing.assert_array_equal(marked,[False,True])


def test_distance_limits():
    field = dict(anchor_distance=np.array([.1,80.]),face_distance=np.array([.1,80.]))
    geometry = dict(source_bounds=[[0,0,0],[0,0,2]],mesh_objects=1)
    assert limit_distance(field, geometry, 1., 60., 1280., 90.) == [16.,20.]
    np.testing.assert_allclose(field['anchor_distance'],[16.,20.])
    limit_distance(field,geometry,1.,None,1280.,90.)
    np.testing.assert_allclose(field['face_distance'],[10.,10.])
