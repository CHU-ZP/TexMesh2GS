"""Set MESH2GS_BLENDER to a Blender 4.2 executable for the ZIP installation test."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import numpy as np


def test_installed_blender_addon(tmp_path):
    import pytest

    blender = os.getenv("MESH2GS_BLENDER")
    if not blender:
        pytest.skip("Set MESH2GS_BLENDER to test the add-on with real Blender")
    # The installed-wheel job runs outside the checkout with an empty pythonpath.
    script = Path(__file__).resolve().parents[1] / "blender_addon" / "build.py"
    build = runpy.run_path(str(script))["build"]
    package = build(tmp_path / "TexMesh2GS-Blender.zip")
    env = dict(os.environ, BLENDER_USER_SCRIPTS=str(tmp_path / "scripts"),
               BLENDER_USER_CONFIG=str(tmp_path / "config"))
    subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(Path(__file__).resolve()), "--", str(package), sys.executable],
                   env=env, check=True, timeout=240)


def run_in_blender(package, python):
    import bpy
    import bmesh

    assert bpy.app.background
    assert bpy.ops.preferences.addon_install(filepath=str(package),
                                             enable_on_install=True) == {"FINISHED"}
    import texmesh2gs_blender as addon

    assert Path(addon.__file__).is_relative_to(os.environ["BLENDER_USER_SCRIPTS"])
    assert bpy.types.TEXMESH2GS_PT_panel.is_registered
    prefs = bpy.context.preferences.addons[addon.__name__].preferences
    prefs.python_executable = python
    settings = bpy.context.window_manager.texmesh2gs
    settings.bake_size = "256"

    # Leave the default cube unselected. Rotate the UV coordinates so that
    # losing the source UV layer during smart projection changes both axes.
    bpy.ops.mesh.primitive_plane_add(location=(0, 0, 2))
    obj = bpy.context.object
    for item in obj.data.uv_layers.active.data:
        u, v = item.uv
        item.uv = (1 - v, u)
    mat = bpy.data.materials.new("Paint")
    mat.use_nodes = True
    obj.data.materials.append(mat)
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    tex = tree.nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.new("Unsaved", 16, 16, alpha=True)
    pixels = np.ones((16, 16, 4), dtype=np.float32)
    pixels[:, :8, 1:3] = 0
    pixels[:, 8:, [0, 2]] = 0
    pixels[:8, :, 3] = .5
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    tex.image = image
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
    bpy.ops.object.mode_set(mode="EDIT")
    for vertex in bmesh.from_edit_mesh(obj.data).verts:
        vertex.co.z += 1
    bmesh.update_edit_mesh(obj.data)

    def run(name, detail=.6):
        path = package.parent / (name + ".ply")
        settings.output = str(path)
        settings.detail = detail
        assert bpy.ops.texmesh2gs.convert() == {"FINISHED"}
        # Blender's background mode does not drive interactive UI timers.
        while addon._tick() is not None:
            time.sleep(.05)
        bpy.app.timers.unregister(addon._tick)
        assert not list(package.parent.glob(".texmesh2gs-*"))
        assert bpy.context.mode == "EDIT_MESH" and image.is_dirty
        assert not bpy.data.filepath and len(obj.data.uv_layers) == 1
        return path

    assert settings.adaptive
    settings.adaptive = False
    assert not run("empty", .001).exists()
    assert "Increase Detail" in addon._status, addon._status
    for interpolation in ("Linear", "Closest"):
        # Closest forces the path through Cycles baking.
        tex.interpolation = interpolation
        path = run(interpolation)
        assert addon._output == path, addon._status
        with path.open("rb") as f:
            assert f.readline() == b"ply\n"
            for line in f:
                if line == b"end_header\n":
                    break
            rows = np.fromfile(f, "<f4").reshape(-1, 17)
        assert len(rows) and np.isfinite(rows).all()
        np.testing.assert_allclose(rows[:, 2], 3, atol=1.e-5)
        rgb = rows[:, 6:9] * .28209479177 + .5
        opacity = 1 / (1 + np.exp(-rows[:, 9]))
        assert rgb[rows[:, 1] > .4, 0].mean() > .9
        assert rgb[rows[:, 1] < -.4, 1].mean() > .9
        assert .45 < opacity[rows[:, 0] < -.4].mean() < .55
        assert opacity[rows[:, 0] > .4].mean() > .95

    bpy.ops.object.mode_set(mode="OBJECT")
    settings.adaptive = True
    cube = bpy.data.objects["Cube"]
    cube.hide_render = True
    tex.interpolation = "Linear"
    other = obj.copy()
    other.data = obj.data.copy()
    other.name = "No UV – 第二个"
    other.location.x = 5
    other.data.uv_layers.remove(other.data.uv_layers.active)
    bpy.context.collection.objects.link(other)
    skipped = obj.copy()
    skipped.data = obj.data.copy()
    skipped.location.x = 40
    skipped.data.materials[0] = mat.copy()
    skipped_shader = skipped.data.materials[0].node_tree.nodes["Principled BSDF"]
    alpha = skipped_shader.inputs["Alpha"]
    skipped_shader.id_data.links.remove(alpha.links[0])
    alpha.default_value = 0
    bpy.context.collection.objects.link(skipped)
    flat = obj.copy()
    flat.name = "Collapsed"
    flat.scale = (0, 0, 0)
    bpy.context.collection.objects.link(flat)
    bpy.ops.object.select_all(action="DESELECT")
    initial = (len(bpy.data.meshes), len(bpy.data.objects), len(bpy.data.materials))
    settings.scope = "SCENE"
    settings.per_object = True

    def scene_run(name, lighting=False):
        path = package.parent / (name + ".ply")
        settings.output = str(path)
        settings.detail = .2
        settings.world_lighting = lighting
        settings.override_detail = lighting
        if lighting:
            other.select_set(True)
            settings.selected_detail = .35
        assert bpy.ops.texmesh2gs.convert() == {"FINISHED"}
        job = addon._job
        assert job.queue.index == 0 and len(job.queue.items) == 4
        if lighting:
            other.select_set(False)  # Selection was captured at launch.
        while addon._tick() is not None:
            assert not path.exists()
            assert sum(p.is_dir() and p.name.isdigit() for p in job.directory.iterdir()) <= 2
            time.sleep(.025)
        bpy.app.timers.unregister(addon._tick)
        assert addon._output == path, addon._status
        assert job.completed == 4 and job.warnings == 3
        results = {item.name: item.result for item in settings.objects}
        assert results[flat.name] == results[skipped.name] == "Skipped"
        assert sum(int(results[k].replace(",", "")) for k in (obj.name, other.name)) == job.points
        log = addon._diagnostics.read_text(encoding="utf-8")
        assert other.name in log and "no UV" in log and "fully transparent" in log
        assert flat.name in log and "No nondegenerate" in log
        assert "Largest objects" in log and mat.name in log
        assert log.count("Visibility: ") == 1
        if lighting:
            assert any(other.name in line and "Detail 0.35" in line for line in log.splitlines())
            assert log.count("Detail 0.35") == 1
        assert not bpy.context.selected_objects and not other.data.uv_layers
        assert initial == (len(bpy.data.meshes), len(bpy.data.objects), len(bpy.data.materials))
        assert not list(package.parent.glob(".texmesh2gs-*"))
        with path.open("rb") as f:
            header = []
            for line in f:
                if line == b"end_header\n":
                    break
                header.append(line)
            else:
                raise AssertionError("Missing PLY header terminator")
            assert f"element vertex {job.points}\n".encode() in header
            rows = np.fromfile(f, "<f4").reshape(-1, 62 if lighting else 17)
        assert len(rows) == job.points and np.isfinite(rows).all()
        assert rows[:, 0].min() < 0 and 5 < rows[:, 0].max() < 6.01
        np.testing.assert_allclose(rows[:, 2], 3, atol=1.e-5)

    scene_run("visible")
    assert "Input batches: 1" in addon._diagnostics.read_text()
    resident_pid = addon._worker.pid
    scene_run("lit", lighting=True)
    assert addon._worker.pid == resident_pid
    assert "Input batches: 4" in addon._diagnostics.read_text()
    settings.override_detail = False
    settings.world_lighting = False
    # Identical local geometry and material share the baked atlas, but
    # translation must still affect the resulting world-space coordinates.
    obj.select_set(True)
    twin = obj.copy()
    twin.name = "Baked Twin"
    twin.location.x += 10
    bpy.context.collection.objects.link(twin)
    twin.select_set(True)
    other.select_set(False)
    tex.interpolation = "Closest"
    settings.scope = "SELECTED"
    settings.detail = .3

    def pair(name):
        path = package.parent / (name + ".ply")
        settings.output = str(path)
        assert bpy.ops.texmesh2gs.convert() == {"FINISHED"}
        while addon._tick() is not None:
            time.sleep(.02)
        bpy.app.timers.unregister(addon._tick)
        assert addon._output == path, addon._status
        with path.open("rb") as f:
            for line in f:
                if line == b"end_header\n":
                    break
            rows = np.fromfile(f, "<f4").reshape(-1,17)
        assert rows[:,0].min() < 0 and rows[:,0].max() > 10
        return rows

    first = pair("cached")
    report = addon._diagnostics.read_text()
    assert "Cycles bakes: 1, reused: 1" in report
    assert addon._worker.pid == resident_pid
    twin.data = twin.data.copy()
    twin.data.uv_layers.active.data[0].uv.x += .25
    pair("uncached")
    assert "Cycles bakes: 2, reused: 0" in addon._diagnostics.read_text()
    twin.data = obj.data
    # Changing an image between jobs cannot reuse stale pointers or textures.
    pixels[:, :, :3] = [0, 0, 1]
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    changed = pair("blue")
    assert changed[:, 8].mean() > first[:, 8].mean() + .5
    assert addon._worker.pid == resident_pid
    settings.per_object = False
    pair("joint")
    settings.per_object = True
    prefs.keep_alive = False
    np.testing.assert_allclose(pair("isolated"),changed,atol=1.e-5)
    assert addon._worker is None
    prefs.keep_alive = True
    settings.scope = "SCENE"
    for action in ("cancel", "collision"):
        path = package.parent / (action + ".ply")
        settings.output = str(path)
        assert bpy.ops.texmesh2gs.convert() == {"FINISHED"}
        addon._tick()
        if action == "cancel":
            assert bpy.ops.texmesh2gs.cancel() == {"FINISHED"}
        else:
            path.write_bytes(b"other writer")
        while addon._tick() is not None:
            time.sleep(.025)
        bpy.app.timers.unregister(addon._tick)
        assert addon._output is None and not list(package.parent.glob(".texmesh2gs-*"))
        if action == "cancel":
            assert not path.exists() and addon._status == "Cancelled."
        else:
            assert path.read_bytes() == b"other writer" and "Failed" in addon._status

    # A single input batch spans at most 24 small meshes. Each transform
    # and each selected mesh must survive the direct binary path.
    bpy.ops.object.select_all(action="DESELECT")
    triangle = bpy.data.meshes.new("Test triangle")
    triangle.from_pydata([(0.,0.,0.), (1.,0.,0.), (0.,1.,0.)], [], [(0,1,2)])
    solid = bpy.data.materials.new("Red")
    solid.diffuse_color = (1., 0., 0., 1.)
    # New materials in Blender 5.3 already have a shader. Its Base Color
    # is independent of the viewport display color.
    if solid.node_tree:
        shader = solid.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (1., 0., 0., 1.)
    triangle.materials.append(solid)
    for i in range(26):
        instance = bpy.data.objects.new("Piece", triangle)
        bpy.context.collection.objects.link(instance)
        instance.location = (i-1, 0., i)
        instance.select_set(True)
    settings.scope = "SELECTED"
    settings.adaptive = True
    rows = pair("direct")
    report = addon._diagnostics.read_text()
    assert "Input batches: 2" in report and "Direct snapshots: 26" in report
    assert len(settings.objects) == 26 and len(np.unique(rows[:, 2])) == 26
    assert (rows[:,6] > 1.).all() and (rows[:,7:9] < -1.).all()
    addon._idle_since -= 91.
    assert addon._expire_worker() is None and addon._worker is None


if __name__ == "__main__":
    package_path, backend_python = sys.argv[sys.argv.index("--") + 1:]
    run_in_blender(Path(package_path), backend_python)
