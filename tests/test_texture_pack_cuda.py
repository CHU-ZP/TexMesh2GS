import os
import numpy as np
import pytest
from mesh2gaussian.texture_pack_cuda import CudaFrameCache
from mesh2gaussian.texture_partition import triangle_frames,DEFAULT_SIGMA_MULTIPLIER
from mesh2gaussian.texture_partition_initialization import _pack

pytestmark=pytest.mark.skipif(os.environ.get('MESH2GS_TEST_CUDA')!='1',reason='requires CUDA-capable test device')

def test_cuda_triangle_frames_and_pack_match_cpu():
    rng=np.random.default_rng(22);tri=rng.normal(size=(2000,3,3))
    cpu=triangle_frames(tri);gpu=CudaFrameCache(tri)
    try:
        data=gpu.get(0,len(tri))
        for a,b in zip(cpu,data,strict=True):np.testing.assert_array_equal(a,b)
        ids=np.arange(len(tri),dtype=np.int32);colors=rng.random((len(tri),3))
        a=_pack(tri,*cpu[:4],ids,cpu[4],cpu[5],colors,cpu[3],DEFAULT_SIGMA_MULTIPLIER,.99)
        b=gpu.pack(ids,data[4],data[5],colors,data[3],DEFAULT_SIGMA_MULTIPLIER,.99)
        for key in a[0].dtype.names:np.testing.assert_allclose(a[0][key],b[0][key],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(a[1],b[1],rtol=1e-10,atol=1e-12)
        np.testing.assert_array_equal(a[2],b[2]);assert a[3]==b[3]
        assert gpu.pack_gpu_rows>len(tri)*.98
    finally:gpu.close()

def test_cuda_pack_degenerate_covariance_uses_reference_fallback():
    tri=np.array([[[0.,0.,0.],[2.,0.,0.],[.4,1.,0.]]])
    g=CudaFrameCache(tri)
    try:
        loc,base,normal,area,mean,cov=g.get(0,1)
        c=np.array([[[1.,0.],[0.,1e-17]]])
        ids=np.array([0],np.int32);rgb=np.array([[.2,.3,.4]])
        a=_pack(tri,loc,base,normal,area,ids,mean,c,rgb,area,DEFAULT_SIGMA_MULTIPLIER,.99)
        b=g.pack(ids,mean,c,rgb,area,DEFAULT_SIGMA_MULTIPLIER,.99)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);assert g.pack_cpu_rows==1
    finally:g.close()
