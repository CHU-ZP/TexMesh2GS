"""Default visibility pass, including the installed CPU wheel and Blender streams."""
from contextlib import ExitStack
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from mesh2gaussian import visibility as vr
from mesh2gaussian.io import DTYPE
from mesh2gaussian.pbr_bundle import _load_sh0


def test_visibility_decisions():
    # The second triangle has an unobserved side. Do not erase its splats,
    # even if a few centers appear to be enclosed.
    f = np.repeat(np.arange(2), 512)
    contact = np.ones(len(f), dtype=int)
    contact[:3] = [3, 2, 0]
    contact[-1] = 3
    e = np.zeros((len(f), 2))
    e[:5] = [[0, 0], [0, 1], [0, 100], [1, 2], [64, 0]]
    e[512:, 1] = 1
    removed, shrunk, split = vr.select(e, contact, f)
    assert np.flatnonzero(removed).tolist() == [0, 1]
    assert np.flatnonzero(shrunk).tolist() == [3]
    assert 0 < split.sum() * 8 <= 0.035 * len(f)
    assert np.all(f[split] == 1)
    assert not (split & (removed | shrunk)).any()


def test_export_and_mapping(tmp_path, monkeypatch):
    md = tmp_path / "surface_metadata"
    md.mkdir(parents=True)
    rows = np.zeros(4, dtype=DTYPE)
    data = rows.view(np.float32).reshape(-1, 17)
    data[:, :2] = [[2, 2], [0.001, 1], [2, 1], [1, 1]]
    data[:, 5] = data[:, 13] = 1
    data[:, 10:13] = np.log([0.2, 0.1, 0.01])
    faces = np.zeros(4, np.int32)
    tri = np.array([[[8., 0, 0], [0, 8., 0], [0, 0, 0]]])
    paths = [tmp_path / key for key in ("rows", "faces", "bary", "boundary")]
    for path, array in zip(paths, [rows, faces, data[:, :2].astype(float)/8,
                                   np.array([True, False, True, False])], strict=True):
        array.tofile(path)
    remove = np.array([False, False, False, True])
    shrink = np.array([False, False, True, False])
    split = np.array([True, True, False, False])
    monkeypatch.setattr(vr, "measure", lambda *a: (np.zeros((4, 2)), np.ones(4), 156))
    monkeypatch.setattr(vr, "select", lambda *a: (remove, shrink, split))
    groups = [dict(faces=[0, 1], material="m", alpha=1., alpha_linked=False)]
    count, report = vr.finalize(tmp_path, paths, tri, groups, {}, 4, "cpu", None)
    result = _load_sh0(tmp_path / "model.ply")
    assert len(result) == count == 11
    assert np.array_equal(np.load(md / "boundary.npy"), [False] + [True] * 10)
    assert np.array_equal(np.load(md / "face.npy"), np.zeros(11))
    assert report["subdivided"] == 1
    assert np.array_equal(result[0], rows[1])  # crossing edge, skip entire split
    assert np.isclose(np.exp(result["scale_0"][1]), 0.2 * vr.SHRINK)
    b = np.load(md / "barycentric.npy")
    weights = np.column_stack([b, 1 - b.sum(1)])
    assert np.all(weights >= 0)
    assert np.allclose(weights @ tri[0], result.view(np.float32).reshape(-1, 17)[:, :3])


def plates():
    tri = np.array([[[0., 0., z], [1., 0., z], [0., 1., z]] for z in (-.002, 0., .002)])
    bary = np.array([(i/10, j/10) for i in range(1, 9) for j in range(1, 10-i)])
    weights = np.column_stack((bary, 1-bary.sum(1)))
    rows = np.zeros(len(bary)*3, dtype=DTYPE)
    raw = rows.view(np.float32).reshape(-1,17)
    raw[:,:3] = (weights @ tri).reshape(-1,3)
    raw[:,5] = raw[:,13] = 1.
    raw[:,9] = 4.6
    raw[:,10:13] = np.log([.065,.065,1.e-6])
    return tri, rows, np.repeat(np.arange(3), len(bary)).astype(np.int32), np.tile(bary,(3,1))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if os.getenv("MESH2GS_TEST_CUDA") == "1" else []))
def test_parallel_surfaces(device):
    tri, rows, faces, bary = plates()
    solid = np.ones(3, np.int32)
    plan = vr.refine(tri, solid, rows, faces, bary, device)
    assert plan.probes > 0 and plan.shrink.any()
    # Linked and baked opacity must both prevent a layer from occluding its neighbours.
    groups = [dict(faces=[i, i+1], material=str(i), alpha=1., alpha_linked=False) for i in range(3)]
    for mask in ({"1": (.5, None)}, {"1": (1., "alpha.npy")}):
        assert vr.opaque_faces(groups, 3, mask).tolist() == [1, 0, 1]
    groups[1]["alpha_linked"] = True
    opaque = vr.opaque_faces(groups, 3, {})
    assert opaque.tolist() == [1, 0, 1]
    protected = vr.refine(tri, opaque, rows, faces, bary, device)
    assert protected.keep.all() and not protected.shrink.any()


@pytest.mark.parametrize("lit", [False, True])
def test_blender_merged_visibility(tmp_path, lit):
    # Blender is separate from the wheel in the installed-package job.
    path = Path(__file__).resolve().parents[1] / "blender_addon/texmesh2gs_blender/batch.py"
    batch = runpy.run_path(str(path))
    tri, rows, faces, bary = plates()
    reference = vr.refine(tri, np.ones(3, np.int32), rows, faces, bary, "cpu")
    output = tmp_path / "model.ply"
    with ExitStack() as stack:
        mapping = batch["SceneMapping"](stack, tmp_path)
        with output.open("wb") as stream:
            merged = batch["PlyStream"](stream, lit)
            dtype = np.dtype([(key, "<f4") for key in merged.fields])
            source = np.zeros(len(rows), dtype=dtype)
            for key in rows.dtype.names:
                source[key] = rows[key]
            if lit:
                source["f_rest_44"] = np.arange(len(rows))
            for index in range(3):
                group = dict(faces=[0, 1], material="m", alpha=1., alpha_linked=False)
                mapping.add_mesh(tri[index:index+1], [group], {})
                ids = faces == index
                mapping.add_samples(np.zeros(ids.sum(), np.int32), bary[ids])
                stream.write(source[ids].tobytes())
                merged.count += int(ids.sum())
            merged.header()
        count = mapping.finish(output, merged, "cpu", lambda *a, **k: None, lambda s: None)
    result = np.fromfile(output, dtype=dtype, offset=merged.header_size)
    assert len(result) == count == reference.count
    assert np.array_equal(result, np.concatenate([b for _, b, _ in reference.blocks(source)]))
    assert not np.array_equal(result, source)
