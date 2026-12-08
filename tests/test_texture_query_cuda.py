import os
import numpy as np
import pytest
from mesh2gaussian.texture_cuda import LEAF_DTYPE
from mesh2gaussian.texture_pyramid import TexturePyramid
from mesh2gaussian.texture_query_cuda import CudaPyramid

from mesh2gaussian.local_cpu import CpuPyramid
BACKENDS=[CpuPyramid]+([CudaPyramid] if os.environ.get('MESH2GS_TEST_CUDA')=='1' else [])

def pack(polys):
    p=np.zeros(len(polys),LEAF_DTYPE)
    for i,q in enumerate(polys):p[i]['n']=len(q);p[i]['polygon'][:len(q)]=q
    return p

@pytest.mark.parametrize('Pyramid',BACKENDS)
@pytest.mark.parametrize('boundary',[0,3])
def test_cuda_pyramid_matches_reference_for_repeat_and_odd_sizes(boundary,Pyramid):
    rng=np.random.default_rng(321)
    pyr=TexturePyramid(rng.random((63,97,3),dtype=np.float32),boundary,native=True)
    base=np.array([[0.,0.],[.9,.1],[.37,1.]])
    polys=list(base[None]*rng.uniform(.001,3.,(100,1,1))+rng.uniform(-1.,1.,(100,1,2)))
    polys += [np.array([[.1,.5],[.9,.5001],[.9,.5002]]),
              np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]),
              np.array([[-.7,.2],[.1,-.4],[1.2,-.1],[1.4,.7],[.8,1.3],[-.4,1.1]])]
    mappings=np.tile([1.,0.,0.,1.,0.,0.],(len(polys),1))
    g=Pyramid(pyr)
    try:
        s,m=g.query(pack(polys),mappings)
        assert (m>=0).all()
        cpu=np.stack([pyr.query(p) for p in polys])
        np.testing.assert_allclose(s,cpu,rtol=1e-9,atol=1e-8)
    finally:g.close()

@pytest.mark.parametrize("Pyramid",BACKENDS)
def test_cuda_pyramid_quadrature_and_degenerate_uv_paths(Pyramid):
    rng=np.random.default_rng(11)
    pyr=TexturePyramid(rng.random((31,43,3),dtype=np.float32),3,native=True)
    p=np.array([[0.,0.],[1.,0.],[.2,.7],[0.,.5]])
    entries=np.tile([1.,0.,0.,1.,0.,0.],(3,1))
    entries[0]=[.001,0.,0.,.001,-.1,.99] # small UV footprint
    entries[1]=[40.,0.,0.,50.,-1.,2.]  # bounded repeat quadrature
    entries[2]=[.4,.1,0.,0.,.2,.4]    # line UV mapping, surface quadrature
    g=Pyramid(pyr)
    try:
        s,mode=g.query(pack([p]*3),entries)
        assert mode.tolist()==[1,1,2]
        wants=[]
        for i,j in enumerate(entries):
            J=j[:4].reshape(2,2);off=j[4:]
            mapper=lambda q:q@J.T+off
            wants.append(pyr.quadrature(p,mapper) if i==2 else pyr.query(mapper(p)))
        np.testing.assert_allclose(s,wants,rtol=1e-10,atol=1e-8)
    finally:g.close()
