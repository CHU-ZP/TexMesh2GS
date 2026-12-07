import numpy as np
from mesh2gaussian.direction import DirectionSettings,DirectionPartition,aspect
from mesh2gaussian.texture_partition import Region,PartitionSettings,polygon_moments
from mesh2gaussian.texture_pyramid import TexturePyramid
from mesh2gaussian.weighted_integration import WeightedLegacyPartition

def test_covariance_weighted_direction_and_guard():
    rgb=np.zeros((32,32,3),np.float32);rgb[:,16:]=1
    tex=TexturePyramid(rgb,native=True)
    tri=np.array([[0,0],[.03,0],[0,.03]])
    uv=np.array([[0,0],[1,0],[0,1]])
    st=DirectionSettings(100.,local_texture_rms=8/255,direction_mode='balanced',aspect_guard=4,native_geometry=True)
    p=DirectionPartition(tri,st,pyramid=tex,display=tex,uv=uv)
    # Dominant texture gradient points along the short axis; covariance weighting
    # prefers the major axis because its variance is four times larger.
    for h,grad in ((.015,2.),(.003,1e6)):
        poly=np.array([[0.,0.],[.03,0.],[.03,h],[0.,h]])
        area,center,cov=p._moments(poly)
        r=Region(poly,area,center,cov,None,None,None,None)
        r.display_structure=np.diag([1.,grad]);r.display_variance=.1
        children=p.split_display(r)
        assert children is not None and abs(sum(c.area for c in children)-area)<1e-12
        delta=children[1].center-children[0].center
        assert abs(delta[0])>abs(delta[1])
        assert max(aspect(c.covariance) for c in children)<aspect(cov)
    assert p.guard_fallbacks==1

def test_weighted_legacy_split_runs_when_error_is_active():
    rgb=np.zeros((32,32,3),np.float32);rgb[:,16:]=1
    tex=TexturePyramid(rgb,native=True)
    tri=np.array([[0,0],[1.,0],[0,1.]])
    st=PartitionSettings(2.,1e-3,native_geometry=True,certified_leaf_quadrature=True,defer_forced_texture=True)
    p=WeightedLegacyPartition(tri,st,pyramid=tex,uv=tri)
    leaves=p.run()
    assert p.weighted_calls>0 and p.numerical_stops==0
    assert abs(sum(r.area for r in leaves)-.5)<1e-12
    assert all(r.error<=st.split_threshold for r in leaves)
