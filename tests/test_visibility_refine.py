"""Regression tests for the opt-in second pass. No GPU is needed here."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from mesh2gaussian.io import DTYPE, digest
from mesh2gaussian.pbr_bundle import _load_sh0


@pytest.fixture
def vr(monkeypatch):
    # The Windows wheel tests run outside the checkout. Import only the example
    # from the source tree so mesh2gaussian still comes from the installed wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import visibility_refine

    return visibility_refine


def test_visibility_decisions(vr):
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


def test_export_and_mapping(tmp_path, vr):
    base = tmp_path / "init"
    dest = tmp_path / "new"
    md = base / "surface_metadata"
    md.mkdir(parents=True)
    rows = np.zeros(4, dtype=DTYPE)
    data = rows.view(np.float32).reshape(-1, 17)
    data[:, :2] = [[2, 2], [0.001, 1], [2, 1], [1, 1]]
    data[:, 5] = data[:, 13] = 1
    data[:, 10:13] = np.log([0.2, 0.1, 0.01])
    faces = np.zeros(4, np.int32)
    tri = np.array([[[8., 0, 0], [0, 8., 0], [0, 0, 0]]])
    np.save(md / "triangles.npy", tri)
    np.save(md / "face.npy", faces)
    np.save(md / "barycentric.npy", data[:, :2].astype(float) / 8)
    np.save(md / "boundary.npy", np.zeros(4, bool))
    np.save(md / "chart.npy", [0])
    np.save(md / "loop_triangle.npy", [0])
    np.save(md / "uv.npy", np.zeros((1, 3, 2)))
    (md / "groups.json").write_text("[]")
    remove = np.array([False, False, False, True])
    shrink = np.array([False, False, True, False])
    split = np.array([True, True, False, False])
    source = dict(source="input.blend", source_sha256="a", model_sha256="b", triangles=1)
    before = rows.copy()
    vr.write_output(base, dest, rows, faces, source, remove, shrink, split, 156, 0., perf_counter())
    assert np.array_equal(before, rows)
    report = json.loads((dest / "report.json").read_text())
    assert report["model_sha256"] == digest(dest / "model.ply")
    result = _load_sh0(dest / "model.ply")
    assert len(result) == report["gaussians"] == 11
    assert report["subdivided"] == 1
    assert np.array_equal(result[0], rows[1])  # crossing edge, skip entire split
    assert np.isclose(np.exp(result["scale_0"][1]), 0.2 * vr.SHRINK)
    b = np.load(dest / "surface_metadata/barycentric.npy")
    weights = np.column_stack([b, 1 - b.sum(1)])
    assert np.all(weights >= 0)
    assert np.allclose(weights @ tri[0], result.view(np.float32).reshape(-1, 17)[:, :3])
    with pytest.raises(FileExistsError):
        vr.refine(base, dest)
