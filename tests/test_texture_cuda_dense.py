import os
import numpy as np
import pytest
from mesh2gaussian.texture_pyramid import TexturePyramid
from mesh2gaussian.texture_query_cuda import CudaPyramid,LazyCudaPyramid

pytestmark=pytest.mark.skipif(os.environ.get('MESH2GS_TEST_CUDA')!='1',reason='requires CUDA-capable test device')

@pytest.mark.parametrize('shape',[(63,97),(1,19),(32,64),(257,129)])
def test_cuda_pyramid_levels_are_bitwise_identical(shape):
    rgb=np.random.default_rng(123).random((*shape,3),dtype=np.float32)
    cpu=TexturePyramid(rgb,3,native=True);gpu=CudaPyramid.from_rgb(rgb,3)
    try:
        for i,a in enumerate(cpu.levels):
            np.testing.assert_array_equal(gpu.copy_level(i,a.shape),a)
    finally:gpu.close()

def test_cuda_direct_colors_match_cpu():
    from mesh2gaussian.texture_cuda import cuda_direct_colors
    from mesh2gaussian.texture_partition_initialization import _direct_colors
    rng=np.random.default_rng(15);uv=rng.uniform(-2,2,(1000,3,2));tex=rng.random((63,97,3),dtype=np.float32)
    np.testing.assert_allclose(cuda_direct_colors(uv,tex),_direct_colors(tex,uv,np.ones(3)),atol=1e-12,rtol=1e-12)

def test_lazy_pyramid_preserves_cpu_fallback():
    tex=np.random.default_rng(19).random((31,43,3),dtype=np.float32)
    a=LazyCudaPyramid(tex,3,True);assert a.cpu is None and a.gpu is None
    a.device();assert a.cpu is None and a.gpu is not None
    p=np.array([[.1,.2],[.9,.2],[.3,.9]])
    np.testing.assert_array_equal(a.query(p),TexturePyramid(tex,3,native=True).query(p))
    assert a.cpu is not None and a.queries==1
    a.gpu.close()

def test_dense_initializer_matches_previous_cuda(tmp_path):
    import bpy
    from PIL import Image
    from mesh2gaussian.texture_partition_initialization import initialize_texture_partition
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('dense cuda fixture')
    mesh.from_pydata([[0.,0.,0.],[2.2,0.,0.],[.3,.9,0.],[2.3,0.,0.],[2.7,.2,0.],[2.4,1.1,0.]],[],[[0,1,2],[3,4,5]])
    obj=bpy.data.objects.new('dense cuda fixture',mesh);bpy.context.collection.objects.link(obj)
    uv=mesh.uv_layers.new(name='UVMap')
    for i,coord in enumerate([(0,0),(1,0),(.1,1.),(.1,.2),(.7,.3),(.15,.7)]):uv.data[i].uv=coord
    mat=bpy.data.materials.new('dense fixture');mat.use_nodes=True
    f=tmp_path/'tex.png';Image.fromarray(np.random.default_rng(123).integers(0,256,(33,35,3),np.uint8)).save(f)
    img=bpy.data.images.load(str(f));img.pack();node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=img
    mat.node_tree.links.new(node.outputs['Color'],mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color']);mesh.materials.append(mat)
    source=tmp_path/'dense.blend';bpy.ops.wm.save_as_mainfile(filepath=str(source))
    kwargs=dict(split_threshold=.001,max_leaf_area_ratio=.02,extent_aware_area_limit=True,extent_normalization_alpha=.5,
                defer_forced_texture=True,cuda_geometry=True,cuda_leaf_colors=True,cuda_texture_queries=True)
    a=initialize_texture_partition(source,tmp_path/'previous',**kwargs)
    b=initialize_texture_partition(source,tmp_path/'dense',**kwargs,cuda_pyramid=True,bulk_leaf_assembly=True,buffered_writes=True,cuda_direct_sampling=True)
    assert a['model_sha256']==b['model_sha256'] and a['gaussians']==b['gaussians']
    for f in (tmp_path/'previous/surface_metadata').iterdir():
        assert f.read_bytes()==(tmp_path/'dense/surface_metadata'/f.name).read_bytes()
    c=initialize_texture_partition(source,tmp_path/'pack',**kwargs,cuda_pyramid=True,bulk_leaf_assembly=True,
                                       buffered_writes=True,cuda_direct_sampling=True,cuda_frames_pack=True)
    assert c['gaussians']==b['gaussians']
    from plyfile import PlyData
    old=PlyData.read(tmp_path/'dense/model.ply')['vertex'].data;new=PlyData.read(tmp_path/'pack/model.ply')['vertex'].data
    for k in old.dtype.names:np.testing.assert_allclose(old[k],new[k],atol=1e-7,rtol=1e-7)
    for f in (tmp_path/'dense/surface_metadata').iterdir():
        other=tmp_path/'pack/surface_metadata'/f.name
        if f.name=='barycentric.npy':np.testing.assert_allclose(np.load(f),np.load(other),atol=1e-12)
        else:assert f.read_bytes()==other.read_bytes()
    assert c['frame_pack_statistics']['cuda_packed_gaussians']+c['frame_pack_statistics']['cpu_packed_gaussians']==c['gaussians']
