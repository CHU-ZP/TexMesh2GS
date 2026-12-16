import os
import numpy as np
import pytest

pytestmark=pytest.mark.skipif(os.getenv("MESH2GS_TEST_CUDA")!="1",reason="CUDA tests disabled")

def stats():
    return dict.fromkeys(("waves","texture_queries","cpu_texture_queries","texture_splits","geometry_splits",
        "cpu_cut_fallbacks","numerical_stops","depth_stops","max_leaf_radius_pixels","mip_filtered_roots"),0)

@pytest.mark.parametrize("constant", [True,False])
def test_resident_refinement_matches_host(constant,monkeypatch):
    from mesh2gaussian import local_observation as lo
    from mesh2gaussian.observation_field import ObservationField
    from mesh2gaussian.texture_partition import triangle_frames
    from mesh2gaussian.local_cuda import root_leaves,mapping
    from mesh2gaussian.resident_cuda import ResidentDisplayPyramid,LazyColorPyramid
    from mesh2gaussian.color import linear_to_srgb
    from mesh2gaussian.texture_cuda import CudaGeometry
    rng=np.random.default_rng(42)
    tri=rng.normal(size=(24,3,3))
    l,b,_,a,m,C=triangle_frames(tri)
    anchors=rng.normal(size=(24,3))
    dist=np.full(24,2.) if constant else rng.uniform(1.5,3.,24)
    f=ObservationField([0],anchors,[0,24],dist,[3.],width=180)
    vm=np.zeros(len(l),np.int32);rho=f.rho(tri.mean(1),vm)
    uv=rng.uniform(-.2,1.2,(len(l),3,2))
    rgb=rng.random((31,53,3),dtype=np.float32)
    def textures():
        return ResidentDisplayPyramid(linear_to_srgb(rgb).astype(np.float32),3,True),LazyColorPyramid(rgb,0,True)
    const=np.ones(3);disp,pyr=textures()
    st=stats()
    p,col=lo._refine_host(root_leaves(l,a,m,C),mapping(l,uv),tri[:,0],b,rho,vm,f,disp,pyr,rgb,const,st,"cuda")
    ref=(p["root"],p["moment"][:,1:3],CudaGeometry._cov(p["moment"]),col,p["moment"][:,0])
    disp,pyr=textures()
    # Exercise frontier spillage without depending on enormous scenes.
    monkeypatch.setattr(lo,"MAX_WAVE",64)
    st2=stats()
    points = []
    out=lo.refine(l,uv,a,m,C,tri[:,0],b,rho,vm,f,disp,pyr,rgb,const,st2,"cuda",
                  progress=lambda count, stage="Sampling": points.append(count))
    assert len(points) > 2 and points == sorted(points) and points[-1] == len(p)
    for x,y in zip(out,ref,strict=True):
        np.testing.assert_array_equal(x,y)
    for k in ("geometry_splits","texture_splits","texture_queries","numerical_stops"):
        assert st[k]==st2[k]

@pytest.mark.parametrize("shape",[(1,19),(63,97),(257,129)])
def test_reused_rgb_and_display_levels(shape):
    from mesh2gaussian.resident_cuda import ColorPyramid,ResidentDisplayPyramid
    from mesh2gaussian.texture_cuda import cuda_direct_colors
    from mesh2gaussian.local_partition import FastDisplayPyramid
    rng=np.random.default_rng(73)
    rgb=rng.random((*shape,3),dtype=np.float32)
    uv=rng.uniform(-1,2,(1000,3,2))
    p=ColorPyramid.from_rgb(rgb)
    try:np.testing.assert_array_equal(p.direct(uv),cuda_direct_colors(uv,rgb))
    finally:p.close()
    q=ResidentDisplayPyramid(rgb,3,True);q.device()
    cpu=q._cpu();ref=FastDisplayPyramid(rgb,3,True)
    for a,b in zip(cpu.levels,ref.levels,strict=True):np.testing.assert_array_equal(a,b)
    for i in range(8):
        np.testing.assert_array_equal(cpu.query(uv[i]),ref.query(uv[i]))
    q.gpu.close()

def test_batched_reference_cut_exact():
    from mesh2gaussian.local_observation import cpu_cut
    from mesh2gaussian.local_cuda import root_leaves,mapping
    from mesh2gaussian.texture_partition import triangle_frames
    from mesh2gaussian.resident_cuda import exact_cut_batch
    rng=np.random.default_rng(88)
    tri=rng.normal(size=(1000,3,3));l,b,_,a,m,C=triangle_frames(tri)
    p=root_leaves(l,a,m,C);maps=mapping(l,rng.random((len(p),3,2)))
    st=rng.random((len(p),7));st[:,5]*=.1;st[::3,4:]=0.
    tex=(np.arange(len(p))%2==0)
    out,ok=exact_cut_batch(p,maps,st,tex)
    for i in range(len(p)):
        q=cpu_cut(p[i],maps[i],st[i],tex[i])
        assert (q is not None)==bool(ok[i])
        if q is not None:
            np.testing.assert_array_equal(out[i],q)
