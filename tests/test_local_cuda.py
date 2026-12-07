import os
import numpy as np
import pytest
from mesh2gaussian.direction import DirectionSettings,DirectionPartition
from mesh2gaussian.texture_partition import Region,polygon_moments,triangle_frames
from mesh2gaussian.texture_pyramid import TexturePyramid
from mesh2gaussian.texture_cuda import LEAF_DTYPE
from mesh2gaussian.local_cuda import cuda_cut,root_leaves,refine
pytestmark=pytest.mark.skipif(os.getenv('MESH2GS_TEST_CUDA')!='1',reason='CUDA test opt-in')

def test_covariance_cut_gpu_cpu():
    rng=np.random.default_rng(781)
    tex=TexturePyramid(np.ones((4,4,3),np.float32));tri=np.array([[0,0],[1,0],[0,1.]])
    st=DirectionSettings(10.,native_geometry=True,direction_mode='balanced')
    p=DirectionPartition(tri,st,pyramid=tex,display=tex,uv=tri)
    n=512;arr=np.zeros(n,LEAF_DTYPE);stats=np.zeros((n,7));maps=np.tile([1.,0.,0.,1.,0.,0.],(n,1));expected=[]
    for i in range(n):
        w,h=rng.uniform(.5,3),rng.uniform(.1,.5)
        poly=np.array([[0,0],[w,0],[w*.8,h],[w*.1,h]])
        t=rng.uniform(-np.pi,np.pi);rot=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        poly=poly@rot.T
        a,c,cov=p._moments(poly);A=rng.normal(size=(2,2));S=A.T@A
        r=Region(poly,a,c,cov,None,None,None,None);r.display_structure=S;r.display_variance=.1
        before=p.guard_fallbacks;child=p.split_display(r)
        expected.append((child,p.guard_fallbacks-before))
        arr[i]['root']=i;arr[i]['n']=4;arr[i]['polygon'][:4]=poly
        arr[i]['moment']=[a,*c,cov[0,0],cov[0,1],cov[1,1]]
        stats[i,4:]=[S[0,0],S[0,1],S[1,1]]
    out,rc,g,d=cuda_cut(arr,maps,stats,np.ones(n,bool),st)
    assert np.count_nonzero(rc)==0
    for i,(child,guard) in enumerate(expected):
        assert child is not None and g[i]==guard
        for j,c in enumerate(child):
            np.testing.assert_allclose(out[i,j]['moment'],[c.area,*c.center,c.covariance[0,0],c.covariance[0,1],c.covariance[1,1]],rtol=1e-10,atol=1e-12)

def test_gpu_ambiguity_requires_cpu():
    st=DirectionSettings(10.,direction_mode='balanced')
    p=np.zeros(1,LEAF_DTYPE)
    poly=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    a,c,cov=polygon_moments(poly);p['n']=4;p['polygon'][0,:4]=poly;p['moment'][0]=[a,*c,cov[0,0],cov[0,1],cov[1,1]]
    _,rc,_,_=cuda_cut(p,np.array([[1.,0.,0.,1.,0.,0.]]),np.ones((1,7)),np.ones(1,bool),st)
    assert rc[0]!=0

def test_resident_color_reuses_texture_and_matches_reference():
    from mesh2gaussian.texture_query_cuda import CudaPyramid
    from mesh2gaussian.texture_cuda import cuda_colors
    from mesh2gaussian.local_cuda import mapping
    rng=np.random.default_rng(671)
    tex=rng.random((17,29,3),dtype=np.float32)
    local=np.array([[[0.,0.],[1.,0.],[.1,.8]]]*128)
    area=np.full(128,.4);center=local.mean(1)
    off=local-center[:,None];cov=np.einsum('nki,nkj->nij',off,off)/12
    uv=rng.uniform(-2.,3.,size=(128,3,2))
    leaves=root_leaves(local,area,center,cov);maps=mapping(local,uv)
    device=CudaPyramid.from_rgb(tex,3)
    # Exercise repeated large and small batches on the same scratch buffers.
    q,mode=device.query(leaves,maps)
    ref=cuda_colors(leaves,maps,tex)
    np.testing.assert_allclose(device.colors(leaves,maps),ref,rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(device.colors(leaves[:11],maps[:11]),ref[:11],rtol=1e-13,atol=1e-14)
    assert device.scratch_bytes>0
    q2,m2=device.query(leaves,maps)
    assert np.array_equal(q,q2) and np.array_equal(mode,m2)
