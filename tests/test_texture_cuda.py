import os
import numpy as np
import pytest
from mesh2gaussian.texture_partition import PartitionSettings,TrianglePartition,uv_mapping
from mesh2gaussian.texture_pyramid import TexturePyramid

pytestmark=pytest.mark.skipif(os.environ.get('MESH2GS_TEST_CUDA')!='1',reason='requires CUDA-capable test device')

def settings():
    return PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True,
                defer_forced_texture=True,native_geometry=True,certified_leaf_quadrature=True)

def test_wavefront_matches_binary_cpu_tree():
    from mesh2gaussian.texture_cuda import geometry
    rng=np.random.default_rng(17)
    t=np.zeros((40,3,2));t[:,1:,0]=rng.uniform(1.,8.,(40,2));t[:,2,1]=rng.uniform(.1,3.,40)
    s=settings();leaf,status,stats=geometry(t,np.ones(len(t)),np.zeros(len(t),np.uint8),s)
    assert np.count_nonzero(status)<3
    for i in np.flatnonzero(status==0):
        p=TrianglePartition(t[i],s,constant=np.full(3,.4));r=p.run()
        a=leaf[leaf['root']==i]
        assert len(a)==len(r) and stats[i,0]==p.area_limit_splits and stats[i,1]==p.extent_only_splits
        for k,v in enumerate(r):
            np.testing.assert_allclose(a[k]['moment'][:3],np.r_[v.area,v.center],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(a[k]['moment'][3:],[v.covariance[0,0],v.covariance[0,1],v.covariance[1,1]],atol=1e-10,rtol=1e-10)
            assert a[k]['n']==len(v.polygon)
            np.testing.assert_allclose(a[k]['polygon'][:a[k]['n']],v.polygon,atol=1e-10,rtol=1e-10)

def test_cuda_quadrature_matches_cpu_with_repeat_uv():
    from mesh2gaussian.texture_cuda import geometry,cuda_colors
    rng=np.random.default_rng(19)
    t=np.array([[[0.,0.],[10.,0.],[9.9,.1]],[[0.,0.],[6.,.45],[1.37,3.21]]])
    uv=rng.uniform(-1,2,(2,3,2));s=settings()
    leaf,status,_=geometry(t,np.ones(len(t)),np.ones(len(t),np.uint8),s);assert not status.any()
    image=rng.random((31,45,3),dtype=np.float32);pyr=TexturePyramid(image)
    mapping=[];expected=[]
    for j in range(len(t)):
        J,off=uv_mapping(t[j],uv[j]);a=leaf[leaf['root']==j]
        expected.extend(pyr.color_quadrature_batch([p['polygon'][:p['n']] for p in a],lambda q:q@J.T+off))
        mapping.extend([np.r_[J.ravel(),off]]*len(a))
    result=cuda_colors(leaf,np.asarray(mapping),image)
    np.testing.assert_allclose(result,np.asarray(expected),atol=1e-12,rtol=1e-11)

def test_near_tie_uses_cpu_fallback():
    from mesh2gaussian.texture_cuda import geometry
    # Equilateral triangle has equal covariance eigenvalues.
    t=np.array([[[0.,0.],[4.,0.],[2.,2*np.sqrt(3.)]]])
    leaves,status,_=geometry(t,np.ones(1),np.zeros(1,np.uint8),settings())
    assert status[0] and not len(leaves)
