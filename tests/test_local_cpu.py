import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mesh2gaussian.local_cpu import CpuPyramid, CpuFrameCache, cpu_cut_batch, cpu_direct_colors
from mesh2gaussian.texture_partition import triangle_frames, DEFAULT_SIGMA_MULTIPLIER
from mesh2gaussian.texture_partition_initialization import _direct_colors, _pack
from mesh2gaussian.texture_pyramid import TexturePyramid
from mesh2gaussian.local_cuda import root_leaves, mapping
from mesh2gaussian.local_observation import CUT

CUDA = os.getenv("MESH2GS_TEST_CUDA") == "1"


@pytest.mark.parametrize("shape", [(63,97),(1,19),(32,64),(257,129)])
def test_cpu_pyramid_levels_match_reference(shape):
    rgb = np.random.default_rng(123).random((*shape,3),dtype=np.float32)
    ref = TexturePyramid(rgb,3,native=True)
    p = CpuPyramid.from_rgb(rgb,3)
    try:
        for i,a in enumerate(ref.levels):
            np.testing.assert_array_equal(p.copy_level(i,a.shape),a)
    finally:
        p.close()


def test_cpu_frames_and_pack_match_reference():
    rng = np.random.default_rng(22)
    tri = rng.normal(size=(2000,3,3))
    ref = triangle_frames(tri)
    cache = CpuFrameCache(tri)
    try:
        data = cache.get(0,len(tri))
        for a,b in zip(ref,data,strict=True):
            np.testing.assert_array_equal(a,b)
        ids=np.arange(len(tri),dtype=np.int32);colors=rng.random((len(tri),3))
        a=_pack(tri,*ref[:4],ids,ref[4],ref[5],colors,ref[3],DEFAULT_SIGMA_MULTIPLIER,.99)
        b=cache.pack(ids,data[4],data[5],colors,data[3],DEFAULT_SIGMA_MULTIPLIER,.99)
        for k in a[0].dtype.names:np.testing.assert_allclose(a[0][k],b[0][k],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(a[1],b[1],rtol=1e-10,atol=1e-12)
        np.testing.assert_array_equal(a[2],b[2])
        assert a[3]==b[3]
    finally:cache.close()


def test_cpu_direct_colors_match_reference():
    rng=np.random.default_rng(15)
    uv=rng.uniform(-2,2,(1000,3,2))
    tex=rng.random((63,97,3),dtype=np.float32)
    np.testing.assert_allclose(cpu_direct_colors(uv,tex),_direct_colors(tex,uv,np.ones(3)),atol=1e-12,rtol=1e-12)


def test_cpu_local_split_and_query():
    rng=np.random.default_rng(14)
    tri=rng.normal(size=(512,3,3));local,_,_,areas,mean,cov=triangle_frames(tri)
    leaves=root_leaves(local,areas,mean,cov);uv=rng.uniform(-.4,1.6,(len(tri),3,2));maps=mapping(local,uv)
    rgb=rng.random((39,41,3),dtype=np.float32);p=CpuPyramid.from_rgb(rgb,3)
    try:
        stats,mode=p.query(leaves,maps);assert (mode>=0).all()
        children,status,guard,dirs=cpu_cut_batch(leaves,maps,stats,np.ones(len(tri),bool),CUT)
        good=status==0;assert good.mean()>.95
        np.testing.assert_allclose(children[good]['moment'][:,:,0].sum(1),areas[good],rtol=1e-9)
        colors=p.colors(leaves,maps);assert np.isfinite(colors).all()
        if CUDA:
            from mesh2gaussian.texture_query_cuda import CudaPyramid
            from mesh2gaussian.local_cuda import cuda_cut
            g=CudaPyramid.from_rgb(rgb,3)
            try:
                q,gm=g.query(leaves,maps)
                np.testing.assert_array_equal(mode,gm)
                np.testing.assert_allclose(stats,q,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(colors,g.colors(leaves,maps),atol=1e-12,rtol=1e-12)
                other,cs,cg,cd=cuda_cut(leaves,maps,stats,np.ones(len(tri),bool),CUT)
                np.testing.assert_array_equal(status,cs);np.testing.assert_array_equal(guard,cg)
                np.testing.assert_allclose(children[good]['moment'],other[good]['moment'],rtol=1e-12,atol=1e-12)
            finally:g.close()
    finally:p.close()


def test_current_cpu_initializer_without_cuda(monkeypatch,tmp_path):
    import mesh2gaussian
    import mesh2gaussian.texture_partition_v1 as backend
    def fail():raise AssertionError("explicit CPU path probed CUDA")
    monkeypatch.setattr(backend,'probe_cuda',fail)
    src=tmp_path/'demo.blend'
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'examples/make_demo.py'),str(src)],check=True)
    events = []
    result=mesh2gaussian.initialize_mesh2gaussian(src,tmp_path/'cpu',device='cpu',width=320,
                                                progress=lambda *event: events.append(event))
    assert any(event[0] == "Sampling" for event in events)
    assert events[-2] == ("Writing Gaussian PLY", result["triangles"], result["triangles"],
                          result["gaussians"])
    assert events[-1] == ("Checking output",)
    assert result['device']=='cpu' and result['gaussians']>0 and result['camera_input'] is False
    assert result['model_point_limit'] is None
    vis = result['visibility']
    assert vis['input_gaussians'] - vis['removed'] + 8 * vis['subdivided'] == result['gaussians']
    from mesh2gaussian.io import digest
    assert digest(tmp_path/'cpu/model.ply') == result['model_sha256']
    f=np.load(tmp_path/'cpu/surface_metadata/face.npy')
    assert len(f)==result['gaussians'] and int(f.min())>=0
    if CUDA:
        # The public CUDA entry runs exactly the same local-observation method.
        monkeypatch.undo()
        gpu=mesh2gaussian.initialize_mesh2gaussian(src,tmp_path/'cuda',device='cuda',width=320)
        assert gpu['gaussians']==result['gaussians']
        np.testing.assert_array_equal(f,np.load(tmp_path/'cuda/surface_metadata/face.npy'))
        from plyfile import PlyData
        a=PlyData.read(tmp_path/'cpu/model.ply')['vertex'].data
        b=PlyData.read(tmp_path/'cuda/model.ply')['vertex'].data
        for k in a.dtype.names:np.testing.assert_allclose(a[k],b[k],atol=1e-6,rtol=1e-6)


def test_empty_sampling_reports_detail(tmp_path, monkeypatch):
    import mesh2gaussian
    from mesh2gaussian import local_observation
    src = tmp_path / "demo.blend"
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "examples/make_demo.py"),
                    str(src)], check=True)
    monkeypatch.setattr(local_observation, "face_uniform", lambda ids, seed: np.ones(len(ids)))
    with pytest.raises(ValueError, match="No Gaussians sampled at Detail 0.001. Increase Detail"):
        mesh2gaussian.initialize_mesh2gaussian(src, tmp_path / "empty", device="cpu", detail=.001)
    assert not (tmp_path / "empty").exists()
    assert not list(tmp_path.glob(".empty.local-observation-*"))
