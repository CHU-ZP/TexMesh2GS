import json
import os
from pathlib import Path

import numpy as np
import pytest

from mesh2gaussian.io import _write_ply_header, digest, ATTRIBUTES, SH_C0
from mesh2gaussian.pbr_transfer import (sh_basis, normal_frames, rotate_coefficients,
    hemisphere_quadrature, build_table, TransferEvaluator, TransferTable, save_light,
    project_environment)
from mesh2gaussian.pbr_bundle import (MATERIAL_DTYPE, BUNDLE_SCHEMA, relight, sage_materials)


@pytest.fixture(scope="module")
def table():
    return build_table(3,3,5,28,48,96,backface="mirror-front")


def test_sh_orthonormal_and_rotation():
    d,w = hemisphere_quadrature(16,32)
    d = np.concatenate((d,-d));w=np.tile(w,2)
    y=sh_basis(d)
    np.testing.assert_allclose(y.T@(y*w[:,None]),np.eye(16),atol=2e-14)
    rng=np.random.default_rng(0)
    normals=np.vstack((rng.normal(size=(31,3)),[0,0,-1]))
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    frames=normal_frames(normals)
    np.testing.assert_allclose(frames@frames.swapaxes(1,2),np.tile(np.eye(3),(len(frames),1,1)),atol=1e-14)
    coeff=rng.normal(size=(len(normals),16,3))
    rotated=rotate_coefficients(coeff,frames,3)
    query=d[::17]
    exact=np.einsum("nki,nic->nkc",sh_basis(np.einsum("nij,kj->nki",frames,query)),coeff)
    actual=np.einsum("ki,nic->nkc",sh_basis(query),rotated)
    np.testing.assert_allclose(actual,exact,atol=2e-14)
    np.testing.assert_allclose(rotate_coefficients(rotated,frames.swapaxes(1,2),3),coeff,atol=3e-14)


def independent_brdf(v, incident, roughness, c, m):
    """Independent direct solid-angle quadrature, without GGX half-vector PDF."""
    nv=v[2]
    nl=incident[:,2]
    h=incident+v
    h/=np.linalg.norm(h,axis=1,keepdims=True)
    vh=h@v
    alpha2=roughness**4
    distribution=alpha2/(np.pi*(1+(alpha2-1)*h[:,2]**2)**2)
    left=nl*np.sqrt(alpha2+(1-alpha2)*nv**2)
    right=nv*np.sqrt(alpha2+(1-alpha2)*nl**2)
    spec=distribution/(2*(left+right))
    q=(1-vh)**5
    fd=.04+.96*q
    fm=q+(1-q)*c
    return (1-m)*((1-fd)*c/np.pi+fd*spec)+m*fm*spec


@pytest.mark.parametrize("weighted", [False, True])
def test_transport_matches_independent_direct_integral(table, weighted):
    incoming,weight=hemisphere_quadrature(48,128)
    views,vw=hemisphere_quadrature(24,24)
    yin=sh_basis(incoming)
    front=sh_basis(views);back=sh_basis(views*np.array([1,1,-1]))
    beta=.02 if weighted else 1.
    yout=front+beta*back
    rng=np.random.default_rng(2)
    light=rng.normal(size=16)
    light[0]=4.
    lights=yin@light
    c,m,r=.57,.64,.75
    direct=np.array([np.sum(independent_brdf(v,incoming,r,c,m)*lights*incoming[:,2]*weight) for v in views])
    expected=yout.T@(direct*vw)
    if weighted:
        gram=front.T@(front*vw[:,None])+beta*back.T@(back*vw[:,None])
        expected=np.linalg.solve(gram,expected)
        table=build_table(3,3,5,28,48,96)
    evaluator=TransferEvaluator(table,np.repeat(light[:,None],3,axis=1))
    actual=evaluator(np.ones((1,3))*c,np.array([m]),np.array([r]),np.array([[0.,0.,1.]]))[0,:,0]
    np.testing.assert_allclose(actual,expected,atol=1.7e-3,rtol=1e-2)


def test_covariance_and_linearity(table):
    rng=np.random.default_rng(12)
    n=rng.normal(size=(9,3));n/=np.linalg.norm(n,axis=1,keepdims=True)
    c=rng.random((9,3));m=rng.random(9);r=rng.random(9)
    a=rng.normal(size=(16,3));b=rng.normal(size=(16,3))
    first=TransferEvaluator(table,a)(c,m,r,n)
    second=TransferEvaluator(table,b)(c,m,r,n)
    both=TransferEvaluator(table,2*a+b)(c,m,r,n)
    np.testing.assert_allclose(both,2*first+second,atol=1e-13)
    # An arbitrary rigid rotation of both the light and the material rotates
    # the outgoing SH by exactly the same transformation.
    axis=np.array([[.2,.5,.6]]);axis/=np.linalg.norm(axis)
    R=normal_frames(axis)[0]
    rotate=lambda a:rotate_coefficients(a,np.broadcast_to(R.T,(len(a),3,3)),3)
    rotated_light=rotate(a[None])[0]
    rotated=TransferEvaluator(table,rotated_light)(c,m,r,n@R.T)
    np.testing.assert_allclose(rotated,rotate(first),atol=5e-14)


def test_environment_and_table_roundtrip(table,tmp_path):
    light=project_environment(np.full((128,256,3),.25),3)
    np.testing.assert_allclose(light[0],.25*np.sqrt(4*np.pi),atol=1e-13)
    assert np.abs(light[1:]).max()<2e-4
    path=tmp_path/"lut.npz"
    table.save(path)
    loaded=TransferTable.load(path)
    np.testing.assert_array_equal(table.matrices,loaded.matrices)


def test_two_sided_operator():
    table=build_table(1,1,3,12,20,40,backface="two-sided")
    light=np.zeros((4,3));light[2]=.2;light[0]=2.
    ev=TransferEvaluator(table,light)
    c=np.array([[.5,.5,.5]]);m=np.array([0.]);r=np.array([.5])
    positive=ev(c,m,r,np.array([[0.,0.,1.]]))
    negative=ev(c,m,r,np.array([[0.,0.,-1.]]))
    np.testing.assert_allclose(positive,negative,atol=1e-12)
    assert np.abs(positive[:,2]).max()>.01


def test_sage_duplicate_id_recovery(tmp_path):
    p=tmp_path/"layout.json"
    p.write_text(json.dumps({"rooms":[{"objects":[
        {"id":"a","pbr_parameters":{"metallic":.1,"roughness":.2}},
        {"id":"a","pbr_parameters":{"metallic":.7,"roughness":.3}},
        {"id":"a__instance_002","pbr_parameters":{"metallic":.9,"roughness":.5}},
    ]}]}))
    got=sage_materials(p)
    assert got["a"]==(.1,.2) and got["a__instance_003"]==(.7,.3) and got["a__instance_002"]==(.9,.5)


def test_relight_preserves_geometry_and_encodes_sh(table,tmp_path):
    bundle=tmp_path/"bundle";bundle.mkdir()
    rows=_write_ply_header(bundle/"base_model.ply",3)
    for j,name in enumerate(ATTRIBUTES):
        rows[name]=np.arange(3)+j/20
    rows.flush();del rows
    pbr=np.empty(3,MATERIAL_DTYPE)
    pbr["base_color"]=[[.1,.2,.3],[.8,.1,.2],[.3,.4,.5]]
    pbr["metallic"]=[0,.5,1]
    pbr["roughness"]=[.2,.75,.5]
    pbr["normal"]=[[0,0,1],[0,1,0],[0,0,-1]]
    np.save(bundle/"materials.npy",pbr)
    table.save(bundle/"transfer.npz")
    hashes={p.name:digest(p) for p in bundle.iterdir()}
    (bundle/"manifest.json").write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,count=3,
        files_sha256=hashes,model_sha256=hashes["base_model.ply"])))
    a=np.zeros((16,3));a[0]=2.;a[3]=.3
    path=tmp_path/"light.json";save_light(path,a,3)
    output=tmp_path/"relight.ply"
    relight(bundle,path,output)
    from mesh2gaussian.pbr_bundle import _load_sh0
    from plyfile import PlyData
    base=_load_sh0(bundle/"base_model.ply")
    data=PlyData.read(output)["vertex"].data
    for name in ATTRIBUTES:
        if not name.startswith("f_dc_"):
            np.testing.assert_array_equal(data[name],base[name])
    coeff=np.empty((len(pbr),16,3))
    for c in range(3):
        coeff[:,0,c]=data[f"f_dc_{c}"]+.5/SH_C0
        for j in range(1,16):
            coeff[:,j,c]=data[f"f_rest_{c*15+j-1}"]
    view=np.array([[.6,0,.8]])
    expect=TransferEvaluator(table,a)(pbr["base_color"],pbr["metallic"],pbr["roughness"],pbr["normal"])
    np.testing.assert_allclose(np.einsum("ki,nic->nkc",sh_basis(-view),coeff),
                               np.einsum("ki,nic->nkc",sh_basis(view),expect),atol=2e-7)
    # Changing the light leaves every original package file intact.
    b=2*a
    save_light(tmp_path/"light2.json",b,3)
    relight(bundle,tmp_path/"light2.json",tmp_path/"twice.ply")
    assert digest(output)!=digest(tmp_path/"twice.ply")
    np.save(tmp_path/"local.npy",np.broadcast_to(a,(len(pbr),16,3)))
    relight(bundle,tmp_path/"local.npy",tmp_path/"local.ply",local_light=True)
    assert digest(output)==digest(tmp_path/"local.ply")
    assert all(digest(bundle/name)==h for name,h in hashes.items())


@pytest.mark.skipif(os.getenv("MESH2GS_TEST_CUDA")!="1",reason="CUDA test")
def test_cuda_agrees(table):
    rng=np.random.default_rng(42)
    c=rng.random((100,3));m=rng.random(100);r=rng.random(100);n=rng.normal(size=(100,3))
    a=rng.normal(size=(16,3))
    cpu=TransferEvaluator(table,a,"cpu")(c,m,r,n)
    cuda=TransferEvaluator(table,a,"cuda")(c,m,r,n)
    np.testing.assert_allclose(cuda,cpu,atol=2e-12,rtol=2e-12)


def test_local_incident_light(table):
    rng=np.random.default_rng(7)
    c=rng.random((4,3));m=rng.random(4);r=rng.random(4);n=rng.normal(size=(4,3))
    local=rng.normal(size=(4,16,3))
    out=TransferEvaluator(table,None)(c,m,r,n,incident=local)
    ref=np.concatenate([TransferEvaluator(table,a)(c[i:i+1],m[i:i+1],r[i:i+1],n[i:i+1])
                        for i,a in enumerate(local)])
    np.testing.assert_allclose(out,ref,atol=2e-13)


def test_front_weighted_matches_equal_weight_mirror():
    a=build_table(2,2,3,12,20,40,backface="mirror-front")
    b=build_table(2,2,3,12,20,40,backface="front-weighted",back_weight=1.)
    np.testing.assert_allclose(a.matrices,b.matrices,atol=1e-13)
