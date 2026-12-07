from pathlib import Path
import numpy as np
import pytest
from mesh2gaussian.texture_pyramid import TexturePyramid,clip_box,polygon_area
from mesh2gaussian.texture_partition import (PartitionSettings,TrianglePartition,polygon_moments,
                                          triangle_frames,uv_mapping,decode_statistics)


def test_polygon_uniform_covariance():
    t=np.array([[0.,0.],[2.,0.],[0.,1.]])
    a,m,c=polygon_moments(t)
    assert a==pytest.approx(1.)
    np.testing.assert_allclose(m,[2/3,1/3])
    d=t-m
    np.testing.assert_allclose(c,d.T@d/12)


def test_texture_pyramid_exact_area_and_repeat():
    rng=np.random.default_rng(1);rgb=rng.random((3,5,3),dtype=np.float32)
    p=TexturePyramid(rgb,boundary_level=0)
    unit=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    np.testing.assert_allclose(p.query(unit),p.levels[0].mean((0,1)),rtol=3e-6,atol=1e-6)
    uv=np.array([[.07,.23],[.98,.31],[.2,.89]])
    # Direct exact clipping of each pixel, independent of pyramid traversal.
    a=np.column_stack((uv[:,0]*5,(1-uv[:,1])*3))
    wanted=np.zeros(7);mass=0.
    for y in range(3):
        for x in range(5):
            w=polygon_area(clip_box(a,[x,y],[x+1,y+1]))
            wanted+=w*p.levels[0][y,x];mass+=w
    np.testing.assert_allclose(p.query(uv),wanted/mass,atol=1e-6,rtol=3e-6)
    np.testing.assert_allclose(p.query(uv+[2,-3]),p.query(uv),atol=1e-6)
    np.testing.assert_allclose(p.query(unit*np.array([2,3])),p.query(unit),atol=1e-6)


def test_structure_tensor_maps_uv_direction():
    rgb=np.zeros((16,32,3),np.float32)
    rgb[:]=np.linspace(0,1,32,dtype=np.float32)[None,:,None]
    p=TexturePyramid(rgb,boundary_level=0)
    uv=np.array([[.1,.1],[.9,.1],[.2,.8]])
    stats=p.query(uv)
    assert stats[4]>0 and abs(stats[5])<1e-8 and stats[6]<1e-8
    J=np.array([[0.,2.],[1.,0.]])
    c,var,S=decode_statistics(stats,J)
    _,v=np.linalg.eigh(S)
    assert abs(v[1,-1])>1-1e-8
    assert 0<=var<=.25


def test_threshold_without_count_quota():
    t=np.array([[0.,0.],[1.,0.],[0.,1.]])
    a=TrianglePartition(t,PartitionSettings(2.,.01),constant=np.array([.2,.4,.7]))
    b=TrianglePartition(t,PartitionSettings(2.,.0008),constant=np.array([.2,.4,.7]))
    la,lb=a.run(),b.run()
    assert len(lb)>len(la)>=1
    for p,leaves in [(a,la),(b,lb)]:
        assert p.splits==len(leaves)-1 and not p.numerical_stops
        assert max(x.error for x in leaves)<=p.settings.split_threshold
        assert sum(x.area for x in leaves)==pytest.approx(.5)
    for v in (0,-1,np.nan,np.inf):
        with pytest.raises(ValueError):PartitionSettings(2.,v)


def test_area_limit_splits_flat_triangle_even_below_error_threshold():
    t=np.array([[0.,0.],[2.,0.],[0.,1.]])
    flat=np.array([.2,.4,.7])
    s=PartitionSettings(5.,1.,max_leaf_area_ratio=.02)
    base=TrianglePartition(t,PartitionSettings(5.,1.),constant=flat)
    part=TrianglePartition(t,s,constant=flat)
    assert len(base.run())==1
    leaves=part.run()
    assert len(leaves)>=10
    assert all(r.area<=.1 and r.error<=s.split_threshold for r in leaves)
    assert sum(r.area for r in leaves)==pytest.approx(1.)
    assert part.area_only_splits==part.area_limit_splits==part.splits==len(leaves)-1
    assert not part.numerical_stops
    np.testing.assert_array_equal(s.needs_split(np.array([.05,.2,.05]),np.array([.1,.1,2.])),
                                  [False,True,True])
    for value in (0.,-1.,np.nan,np.inf):
        with pytest.raises(ValueError):
            PartitionSettings(5.,1.,max_leaf_area_ratio=value)


def test_extent_area_equivalent_square_and_rotated_covariance():
    from mesh2gaussian.texture_partition import extent_area
    square=np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])
    a,_,c=polygon_moments(square)
    assert extent_area(c)==pytest.approx(a)
    covs=np.array([c,[[.4,.15],[.15,.2]],[[1.,0.],[0.,.0001]]])
    np.testing.assert_allclose(extent_area(covs),12*np.linalg.eigvalsh(covs)[:,-1])
    with pytest.raises(ValueError,match='requires'):
        PartitionSettings(1.,extent_aware_area_limit=True)


def test_long_sliver_splits_despite_small_area_and_error():
    from mesh2gaussian.texture_partition import extent_area
    t=np.array([[0.,0.],[10.,0.],[9.9,.001]])
    const=np.array([.2,.3,.4])
    base=PartitionSettings(100.,1.,max_leaf_area_ratio=.01)
    new=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True)
    a,m,c=polygon_moments(t)
    assert not base.needs_split(a,base.error(a,c,0),c)
    assert new.needs_split(a,new.error(a,c,0),c)
    assert new.needs_split(np.array([a]),np.array([0.]),c[None]).tolist()==[True]
    assert len(TrianglePartition(t,base,constant=const).run())==1
    part=TrianglePartition(t,new,constant=const);leaves=part.run()
    assert len(leaves)>1 and part.extent_only_splits==part.extent_limit_splits==len(leaves)-1
    assert not part.numerical_stops
    assert all(extent_area(r.covariance)<=1. and r.area<=1. for r in leaves)
    assert sum(r.area for r in leaves)==pytest.approx(a)


def test_e2e_extent_limit_prevents_fast_path_long_gaussian(tmp_path):
    import bpy
    from plyfile import PlyData
    from mesh2gaussian.texture_partition_initialization import initialize_texture_partition
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('sliver fixture')
    mesh.from_pydata([[0.,0.,0.],[10.,0.,0.],[9.9,.001,0.]],[],[[0,1,2]])
    obj=bpy.data.objects.new('sliver fixture',mesh);bpy.context.collection.objects.link(obj)
    source=tmp_path/'sliver.blend';bpy.ops.wm.save_as_mainfile(filepath=str(source))
    base=initialize_texture_partition(source,tmp_path/'base',split_threshold=1.,max_leaf_area_ratio=.01)
    new=initialize_texture_partition(source,tmp_path/'extent',split_threshold=1.,max_leaf_area_ratio=.01,
                                     extent_aware_area_limit=True)
    assert base['gaussians']==base['fast_path_faces']==1
    assert new['gaussians']>1 and new['fast_path_faces']==0 and new['extent_only_splits']>0
    assert new['observed_max_leaf_extent_area_ratio']<=.01 and not new['numerical_stops']
    ply=PlyData.read(tmp_path/'extent/model.ply')['vertex'].data
    assert np.exp(ply['scale_0']).max()<=.65*np.sqrt(.01*new['scene_scale_squared'])*(1+1e-6)
    np.testing.assert_array_equal(np.load(tmp_path/'extent/surface_metadata/face.npy'),np.zeros(len(ply),np.int32))


def test_aspect_constraint_with_extent_floor_terminates_sliver():
    from mesh2gaussian.texture_partition import extent_area,tangent_aspect_ratio
    t=np.array([[0.,0.],[10.,0.],[9.9,.001]])
    base=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True)
    settings=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True,
                               max_leaf_aspect_ratio=8.,aspect_min_extent_ratio=1e-4)
    const=np.array([.2,.4,.6])
    old=TrianglePartition(t,base,constant=const).run()
    part=TrianglePartition(t,settings,constant=const);leaves=part.run()
    assert len(leaves)>len(old) and part.aspect_limit_splits>0 and not part.numerical_stops
    assert all(not settings.exceeds_aspect(r.covariance) for r in leaves)
    assert any(tangent_aspect_ratio(r.covariance)>8 for r in leaves)
    assert all(extent_area(r.covariance)<=.01 or tangent_aspect_ratio(r.covariance)<=8 for r in leaves)
    assert sum(r.area for r in leaves)==pytest.approx(.005)
    with pytest.raises(ValueError,match='minimum extent'):
        PartitionSettings(1.,max_leaf_aspect_ratio=8.)


def test_mixed_extent_reference_changes_only_extent_limit():
    a,c=.1,np.diag([.05,.0001])
    base=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True)
    mix=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True,extent_scale_squared=4.)
    assert not base.exceeds_area(a) and not mix.exceeds_area(a)
    assert base.error(a,c,.2)==mix.error(a,c,.2)
    assert not base.exceeds_extent(c) and mix.exceeds_extent(c)


def test_deferred_forced_texture_has_identical_leaves_and_colors():
    from dataclasses import replace
    rng=np.random.default_rng(8)
    tex=rng.random((31,37,3),dtype=np.float32)
    t=np.array([[0.,0.],[3.,0.],[2.7,.1]])
    uv=np.array([[0.,0.],[1.,0.],[.4,1.]])
    st=PartitionSettings(9.,.0001,max_leaf_area_ratio=.01,extent_aware_area_limit=True,
                         max_leaf_aspect_ratio=8.,aspect_min_extent_ratio=.0001)
    a=TexturePyramid(tex);b=TexturePyramid(tex)
    p=TrianglePartition(t,st,pyramid=a,uv=uv)
    q=TrianglePartition(t,replace(st,defer_forced_texture=True),pyramid=b,uv=uv)
    old,new=p.run(),q.run()
    assert len(old)==len(new) and p.splits==q.splits and p.extent_limit_splits==q.extent_limit_splits
    assert q.deferred_texture_regions>0 and b.queries<a.queries
    for u,v in zip(old,new,strict=True):
        np.testing.assert_array_equal(u.polygon,v.polygon)
        np.testing.assert_array_equal(u.color,v.color)
        np.testing.assert_array_equal(u.covariance,v.covariance)
        assert u.error==v.error


def test_e2e_mixed_extent_and_aspect_report(tmp_path):
    import bpy
    from plyfile import PlyData
    from mesh2gaussian.texture_partition_initialization import initialize_texture_partition
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name,x,l in [('big',0.,5.),('small',6.,1.)]:
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata([[x,0.,0.],[x+l,0.,0.],[x+.99*l,.001,0.]],[],[[0,1,2]])
        obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
    source=tmp_path/'fixture.blend';bpy.ops.wm.save_as_mainfile(filepath=str(source))
    r=initialize_texture_partition(source,tmp_path/'model',split_threshold=1.,max_leaf_area_ratio=.01,
             extent_aware_area_limit=True,extent_normalization_alpha=.5,max_leaf_aspect_ratio=8.,
             aspect_min_extent_ratio=.0001)
    assert r['observed_max_leaf_extent_reference_ratio']<=.01 and not r['numerical_stops']
    assert r['aspect_over_above_floor']==0 and r['aspect_limit_splits']>0
    md=tmp_path/'model/surface_metadata';face=np.load(md/'face.npy');chart=np.load(md/'chart.npy')
    ply=PlyData.read(tmp_path/'model/model.ply')['vertex'].data
    ref=np.asarray(r['extent_reference_scale_squared'])[chart[face]]
    assert np.max((np.exp(ply['scale_0'].astype(float))/.65)**2/ref)<=.01*(1+1e-6)


def test_native_texture_exact_integration_and_repeat():
    rng=np.random.default_rng(12);rgb=rng.random((31,43,3),dtype=np.float32)
    for boundary in (0,3):
        a=TexturePyramid(rgb,boundary);b=TexturePyramid(rgb,boundary,native=True)
        for i in range(20):
            p=np.array([[0.,0.],[.9,.1],[.4,.9]])*rng.uniform(.1,1.5)+rng.uniform(-1,1,2)
            np.testing.assert_allclose(b.query(p),a.query(p),rtol=1e-9,atol=1e-8)


def test_native_geometry_moments_and_clip():
    from mesh2gaussian import texture_native as n
    from mesh2gaussian.texture_pyramid import clip_halfplane
    rng=np.random.default_rng(13)
    for i in range(30):
        p=np.array([[0.,0.],[3.,0.],[2.4,.9],[.1,.4]])@rng.normal(size=(2,2))
        d=rng.normal(size=2);q=p@d;threshold=(q.min()+q.max())*.5
        a=clip_halfplane(p,d,threshold);b=n.clip_halfplane(p,d,threshold)
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
        ar,mu,c=polygon_moments(a);br,bm,bc=n.polygon_moments(b)
        assert ar==pytest.approx(br,rel=1e-10)
        np.testing.assert_allclose(mu,bm,atol=1e-10)
        np.testing.assert_allclose(c,bc,atol=1e-10)


def test_certified_leaf_fast_path_preserves_partition():
    from dataclasses import replace
    from mesh2gaussian.texture_partition import extent_area
    rng=np.random.default_rng(4);tex=rng.random((37,41,3),dtype=np.float32)
    t=np.array([[0.,0.],[4.,0.],[3.7,.2]]);uv=np.array([[0.,0.],[1.,0.],[.3,1.]])
    s=PartitionSettings(20.,.0005,max_leaf_area_ratio=.0008,extent_aware_area_limit=True,defer_forced_texture=True)
    a=TexturePyramid(tex);b=TexturePyramid(tex,native=True)
    p=TrianglePartition(t,s,pyramid=a,uv=uv)
    q=TrianglePartition(t,replace(s,certified_leaf_quadrature=True),pyramid=b,uv=uv)
    old,new=p.run(),q.run()
    assert len(old)==len(new) and q.certified_leaf_quadrature_count>0 and b.queries<a.queries
    for x,y in zip(old,new,strict=True):
        np.testing.assert_array_equal(x.polygon,y.polygon)
        np.testing.assert_array_equal(x.covariance,y.covariance)
        assert np.isfinite(y.color).all() and y.error<=s.split_threshold
        if y.quadrature_leaf:
            np.testing.assert_allclose(y.color,b.quadrature(y.polygon,lambda p:p@q.J.T+q.offset)[:3],atol=1e-10)


def test_direct_multi_cut_preserves_area_and_constraints():
    from mesh2gaussian.texture_partition import extent_area
    t=np.array([[0.,0.],[10.,0.],[9.9,.001]])
    s=PartitionSettings(100.,1.,max_leaf_area_ratio=.01,extent_aware_area_limit=True,
                        native_geometry=True,geometry_multi_cut=True)
    p=TrianglePartition(t,s,constant=np.array([.1,.2,.3]));leaves=p.run()
    assert p.multi_cut_events>0 and p.splits==len(leaves)-1 and not p.numerical_stops
    assert sum(r.area for r in leaves)==pytest.approx(.005)
    assert all(not s.needs_split(r.area,r.error,r.covariance) for r in leaves)


def test_mixed_reference_scale_combines_materials_and_hard_cutoff():
    from mesh2gaussian.texture_partition_initialization import mixed_reference_scale_squared,keep_face_mask
    t=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],
                [[2.,0.,0.],[3.,0.,0.],[3.,1.,0.]],
                [[5.,0.,0.],[7.,0.,0.],[5.,2.,0.]]])
    g=[{'object_index':0,'faces':[0,1]},
       {'object_index':0,'faces':[1,2]},
       {'object_index':1,'faces':[2,3]}]
    scene_sq=53.
    expected=np.array([10.,10.,8.])
    np.testing.assert_allclose(mixed_reference_scale_squared(t,g,scene_sq,0.),scene_sq)
    np.testing.assert_allclose(mixed_reference_scale_squared(t,g,scene_sq,1.),expected)
    ref=mixed_reference_scale_squared(t,g,scene_sq,.5)
    np.testing.assert_allclose(ref,np.sqrt(scene_sq*expected))
    np.testing.assert_allclose(mixed_reference_scale_squared(t,g[::-1],scene_sq,.5),ref[::-1])
    np.testing.assert_allclose(mixed_reference_scale_squared(t*3.+7,g,scene_sq*9,.5),ref*9)
    threshold=.01*ref[0]
    np.testing.assert_array_equal(keep_face_mask([threshold*.9,threshold,threshold*1.1],ref[0],.01,mode='hard'),
                                  [False,True,True])
    for alpha in (-.1,1.1,float('nan')):
        with pytest.raises(ValueError):mixed_reference_scale_squared(t,g,scene_sq,alpha)


def test_e2e_face_cutoff_preserves_original_ids(tmp_path):
    import bpy
    from plyfile import PlyData
    from mesh2gaussian.texture_partition_initialization import initialize_texture_partition
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('mixed area fixture')
    mesh.from_pydata([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.],
                      [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[],[[0,1,2],[3,4,5]])
    obj=bpy.data.objects.new('mixed area fixture',mesh)
    bpy.context.collection.objects.link(obj)
    source=tmp_path/'cutoff.blend';bpy.ops.wm.save_as_mainfile(filepath=str(source))
    baseline=initialize_texture_partition(source,tmp_path/'all',split_threshold=.2)
    r=initialize_texture_partition(source,tmp_path/'filtered',split_threshold=.2,
                                   min_face_area_ratio=.01,normalization_alpha=.5,face_sampling_mode='hard')
    assert baseline['gaussians']==2 and r['gaussians']==r['base_gaussians']==r['sampled_faces']==1
    assert r['zero_sample_faces']==1 and r['triangles']==2
    assert r['skipped_surface_area_world_units_squared']==pytest.approx(.00005)
    md=tmp_path/'filtered/surface_metadata'
    np.testing.assert_array_equal(np.load(md/'face.npy'),[1])
    np.testing.assert_array_equal(np.load(md/'triangles.npy'),np.load(tmp_path/'all/surface_metadata/triangles.npy'))
    old=PlyData.read(tmp_path/'all/model.ply')['vertex'].data
    new=PlyData.read(tmp_path/'filtered/model.ply')['vertex'].data
    np.testing.assert_array_equal(new,old[[1]])
    with pytest.raises(ValueError,match='all source faces'):
        initialize_texture_partition(source,tmp_path/'empty',min_face_area_ratio=1.,face_sampling_mode='hard')
    assert not (tmp_path/'empty').exists()
    # With a 0.5 retention probability, find a seed that retains the tiny face.
    from mesh2gaussian.texture_partition_initialization import face_uniform
    seed=next(i for i in range(100) if face_uniform(np.array([0]),i)[0]<.5)
    prob=initialize_texture_partition(source,tmp_path/'prob',split_threshold=.2,
                                     min_face_area_ratio=.00005,face_sampling_seed=seed)
    assert prob['face_sampling_mode']=='probabilistic' and prob['face_sampling_seed']==seed
    assert prob['below_threshold_faces']==prob['retained_below_threshold_faces']==1
    assert prob['expected_retained_below_threshold_faces']==pytest.approx(.5)
    assert prob['gaussians']==2
    np.testing.assert_array_equal(np.load(tmp_path/'prob/surface_metadata/face.npy'),[0,1])
    np.testing.assert_array_equal(PlyData.read(tmp_path/'prob/model.ply')['vertex'].data,old)
    again=initialize_texture_partition(source,tmp_path/'again',split_threshold=.2,
                                      min_face_area_ratio=.00005,face_sampling_seed=seed)
    assert again['model_sha256']==prob['model_sha256']


def test_probabilistic_face_sampling_is_area_proportional_and_chunk_invariant():
    from mesh2gaussian.texture_partition_initialization import face_keep_probabilities,keep_face_mask,face_uniform
    ratios=np.repeat([0.,.01,.1,.5,.9,1.,1.1],20000)
    ids=np.arange(len(ratios),dtype=np.int32)
    ref,threshold=20.,.01
    areas=ratios*ref*threshold
    p=face_keep_probabilities(areas,ref,threshold)
    np.testing.assert_allclose(p,np.minimum(ratios,1.))
    mask=keep_face_mask(areas,ref,threshold,face_ids=ids)
    np.testing.assert_allclose(mask.reshape(7,-1).mean(1),np.minimum([0.,.01,.1,.5,.9,1.,1.1],1.),atol=.012)
    np.testing.assert_array_equal(mask,keep_face_mask(areas,ref,threshold,face_ids=ids))
    np.testing.assert_array_equal(mask[::-1],keep_face_mask(areas[::-1],ref,threshold,face_ids=ids[::-1]))
    np.testing.assert_array_equal(mask,np.concatenate([keep_face_mask(areas[i:i+1013],ref,threshold,face_ids=ids[i:i+1013])
                                                       for i in range(0,len(ids),1013)]))
    np.testing.assert_array_equal(mask,keep_face_mask(areas*9,ref*9,threshold,face_ids=ids))
    assert np.any(mask!=keep_face_mask(areas,ref,threshold,face_ids=ids,seed=42))
    assert mask[ratios>=1].all() and not mask[ratios==0].any()
    with pytest.raises(ValueError):keep_face_mask(areas,ref,threshold)
    for seed in (-1,2**64,.5):
        with pytest.raises(ValueError):face_uniform(ids,seed)


def test_checker_texture_causes_more_splits_than_flat():
    t=np.array([[0.,0.],[1.,0.],[0.,1.]])
    y,x=np.mgrid[:48,:48]
    checker=np.repeat((((x//6+y//6)%2).astype(np.float32))[...,None],3,axis=2)
    p=TexturePyramid(checker,boundary_level=2)
    settings=PartitionSettings(2.,.003,geometry_weight=.15,texture_weight=1.)
    flat=TrianglePartition(t,settings,constant=np.array([.5,.5,.5])).run()
    textured=TrianglePartition(t,settings,pyramid=p,uv=t.copy()).run()
    assert len(textured)>len(flat)
    assert max(r.error for r in textured)<=settings.split_threshold
    assert sum(r.area for r in textured)==pytest.approx(.5)


def test_degenerate_uv_has_finite_color_and_texture_gradient():
    t=np.array([[0.,0.],[1.,0.],[0.,1.]])
    rgb=np.broadcast_to(np.linspace(0,1,16,dtype=np.float32)[None,:,None],(16,16,3))
    p=TexturePyramid(rgb)
    uv=np.array([[.1,.5],[.9,.5],[.4,.5]])
    r=TrianglePartition(t,PartitionSettings(2.,.01),pyramid=p,uv=uv).run()
    assert np.isfinite([v.error for v in r]).all()
    assert np.isfinite([v.color for v in r]).all()


def test_e2e_sh0_metadata_and_source_correspondence(tmp_path):
    import bpy
    from PIL import Image
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    import json
    from mesh2gaussian.texture_partition_initialization import initialize_texture_partition,METHOD
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('partition fixture')
    mesh.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]])
    obj=bpy.data.objects.new('partition fixture',mesh)
    bpy.context.collection.objects.link(obj)
    uv=mesh.uv_layers.new(name='UVMap')
    for i,coord in enumerate([(0,0),(1,0),(0,1)]):uv.data[i].uv=coord
    material=bpy.data.materials.new('checker');material.use_nodes=True
    y,x=np.mgrid[:32,:32];rgb=np.repeat(((x//4+y//4)%2*255).astype(np.uint8)[...,None],3,axis=2)
    file=tmp_path/'checker.png';Image.fromarray(rgb).save(file)
    image=bpy.data.images.load(str(file));image.pack()
    nodes=material.node_tree.nodes;node=nodes.new('ShaderNodeTexImage');node.image=image
    material.node_tree.links.new(node.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])
    mesh.materials.append(material)
    source=tmp_path/'fixture.blend';bpy.ops.wm.save_as_mainfile(filepath=str(source))
    high=initialize_texture_partition(source,tmp_path/'high',split_threshold=.2)
    low=initialize_texture_partition(source,tmp_path/'low',split_threshold=.005)
    assert high['gaussians']==1 and low['gaussians']>1
    for report in (high,low):
        assert report['native_texture'] and report['native_geometry'] and report['certified_leaf_quadrature']
        assert not report['geometry_multi_cut'] and report['partition_workers']==1
    legacy=initialize_texture_partition(source,tmp_path/'legacy',split_threshold=.005,
                                        native_texture=False,native_geometry=False,certified_leaf_quadrature=False)
    assert not legacy['native_texture'] and not legacy['native_geometry'] and not legacy['certified_leaf_quadrature']
    assert legacy['gaussians']==low['gaussians']
    capped=initialize_texture_partition(source,tmp_path/'capped',split_threshold=.2,
                                        max_leaf_area_ratio=.025)
    assert capped['gaussians']>=10 and capped['area_only_splits']>0
    assert capped['observed_max_leaf_area_ratio']<=.025
    assert capped['numerical_stops']==0
    assert capped['max_leaf_area_world_units_squared']==pytest.approx(.05)
    native=initialize_texture_partition(source,tmp_path/'native',split_threshold=.005,
                                        native_texture=True,partition_workers=2)
    assert native['gaussians']==low['gaussians']
    from plyfile import PlyData
    old=PlyData.read(tmp_path/'low/model.ply')['vertex'].data
    nn=PlyData.read(tmp_path/'native/model.ply')['vertex'].data
    for name in old.dtype.names:np.testing.assert_allclose(nn[name],old[name],atol=1e-6,rtol=1e-6)
    assert low['gaussians']==low['triangles']+low['splits']
    assert low['numerical_stops']==0
    assert low['max_leaf_error_or_conservative_upper_bound']<=.005
    init=json.loads((tmp_path/'low/initialization_report.json').read_text());metadata=tmp_path/'low/surface_metadata'
    assert init['method']==METHOD and init['training'] is False
    rows=PlyData.read(tmp_path/'low/model.ply')['vertex'].data
    faces=np.load(metadata/'face.npy');bary=np.load(metadata/'barycentric.npy')
    triangles=np.load(metadata/'triangles.npy')
    assert len(rows)==len(faces)==len(bary)==low['gaussians']
    np.testing.assert_array_equal(faces,np.zeros(len(rows),np.int32))
    b=np.column_stack((bary,1-bary.sum(1)))
    assert b.min()>=-1e-10
    expected=np.einsum('ni,nij->nj',b,triangles[faces])
    np.testing.assert_allclose(expected,np.column_stack([rows[k] for k in 'xyz']),atol=1e-6)
    q=np.column_stack([rows[f'rot_{i}'] for i in range(4)])
    norms=Rotation.from_quat(q,scalar_first=True).as_matrix()[:,:,2]
    np.testing.assert_allclose(norms,np.column_stack([rows['n'+k] for k in 'xyz']),atol=1e-6)
    assert np.isfinite(np.column_stack([rows[f'scale_{i}'] for i in range(3)])).all()
    with pytest.raises(FileExistsError):
        initialize_texture_partition(source,tmp_path/'low')


def test_coarse_scanline_query_preserves_constant_and_smooth_gradient():
    y,x=np.mgrid[:63,:97]
    rgb=np.stack((x/96,y/62,np.full_like(x,.4,dtype=float)),axis=-1).astype(np.float32)
    exact=TexturePyramid(rgb,boundary_level=0)
    fast=TexturePyramid(rgb,boundary_level=3)
    uv=np.array([[.05,.1],[.88,.2],[.6,.96],[.15,.71]])
    a,b=exact.query(uv),fast.query(uv)
    np.testing.assert_allclose(a[:4],b[:4],atol=.01,rtol=.03)
    np.testing.assert_allclose(fast.query(uv+[1,-2]),b,atol=.01,rtol=.001)
    assert fast.row_prefix
    const=TexturePyramid(np.broadcast_to([.2,.5,.7],(63,97,3)),boundary_level=3)
    np.testing.assert_allclose(const.query(uv)[:3],[.2,.5,.7],atol=1e-6)
