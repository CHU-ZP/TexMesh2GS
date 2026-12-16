"""Portable, illumination-independent PBR payload for an existing SH0 initialization."""
from collections import Counter
from pathlib import Path
import json
import math
import shutil
import tempfile
import time
import zipfile

import numpy as np
from numpy.lib.format import open_memmap

from .color import srgb_to_linear
from .io import ATTRIBUTES, DTYPE, SH_C0, digest
from .pbr_transfer import SCHEMA, TransferTable, TransferEvaluator, load_light

MATERIAL_DTYPE = np.dtype([("base_color", "<f4", (3,)), ("metallic", "<f4"),
                           ("roughness", "<f4"), ("normal", "<f4", (3,))])
BUNDLE_SCHEMA = "texmesh2gs.pbr-bundle.v1"


def _load_sh0(path):
    path = Path(path)
    with path.open("rb") as f:
        if f.readline().strip() != b"ply" or f.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary little-endian initialization PLY")
        fields = []
        count = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Incomplete PLY header")
            parts = line.decode("ascii").strip().split()
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts[:1] == ["property"] and len(parts) == 3 and parts[1] == "float":
                fields.append(parts[2])
            elif parts == ["end_header"]:
                break
            elif parts[:1] not in (["comment"], ["obj_info"]):
                raise ValueError("Unsupported PLY header")
        offset = f.tell()
    if count is None or count <= 0 or fields != ATTRIBUTES or path.stat().st_size != offset+count*DTYPE.itemsize:
        raise ValueError("PLY is not the standard TexMesh2GS SH0 initialization layout")
    return np.memmap(path, dtype=DTYPE, mode="r", offset=offset, shape=(count,))


def _new_ply(path, count, degree):
    extra = [f"f_rest_{j}" for j in range(3*((degree+1)**2-1))]
    keys = ATTRIBUTES[:9]+extra+ATTRIBUTES[9:]
    dtype = np.dtype([(key, "<f4") for key in keys])
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {count}\n"+"".join(f"property float {key}\n" for key in keys)+"end_header\n").encode()
    with Path(path).open("wb") as f:
        f.write(header)
        f.truncate(len(header)+count*dtype.itemsize)
    return np.memmap(path, dtype=dtype, mode="r+", offset=len(header), shape=(count,))


def sage_materials(path):
    """Recover per-instance scalar materials from SAGE's original layout.

    Match the duplicate-id renaming performed by the existing SAGE converter;
    the original ZIP, Blender file, PLY and face mapping are never modified.
    """
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [s for s in z.namelist() if Path(s).name.startswith("layout_") and s.endswith(".json")]
            if len(names) != 1:
                raise ValueError("Expected one layout JSON in SAGE ZIP")
            data = json.loads(z.read(names[0]))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    objects = [o for room in data["rooms"] for o in room["objects"]]
    used = {o["id"] for o in objects}
    seen = Counter()
    result = {}
    for obj in objects:
        original = obj["id"]
        seen[original] += 1
        name = original
        if seen[original] > 1:
            suffix = seen[original]
            name = f"{original}__instance_{suffix:03d}"
            while name in used:
                suffix += 1
                name = f"{original}__instance_{suffix:03d}"
            used.add(name)
        p = obj.get("pbr_parameters")
        if not p or "metallic" not in p or "roughness" not in p:
            raise ValueError(f"No original PBR parameters for SAGE object {original}")
        result[name] = _scalar_material(p["metallic"], p["roughness"], name)
    return result


def _scalar_material(metallic, roughness, name):
    m, r = float(metallic), float(roughness)
    if not math.isfinite(m) or not math.isfinite(r) or not 0 <= m <= 1 or not 0 <= r <= 1:
        raise ValueError(f"Invalid metallic/roughness: {name}")
    return m, r


def _blender_material(name):
    import bpy
    if name == "<no material>":
        return 0., .5
    material = bpy.data.materials.get(name)
    if material is None or not material.node_tree:
        raise ValueError(f"Missing PBR material: {name}")
    outputs = [n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output]
    if len(outputs) != 1 or len(outputs[0].inputs["Surface"].links) != 1:
        raise ValueError(f"Unsupported material output: {name}")
    bsdf = outputs[0].inputs["Surface"].links[0].from_node
    if bsdf.type != "BSDF_PRINCIPLED":
        raise ValueError(f"Not a Principled BSDF: {name}")
    for label in ("Metallic", "Roughness", "Normal"):
        if bsdf.inputs[label].is_linked:
            raise ValueError(f"Linked {label} is outside scalar PBR profile: {name}")
    return _scalar_material(bsdf.inputs["Metallic"].default_value,
                            bsdf.inputs["Roughness"].default_value, name)


def _repair_corner_normals(world, polygon_world, triangles, orientation, name):
    """Fill undefined shading corners from their face without changing valid corners.

    Polygon normals retain Blender's shading orientation under reflected transforms.
    The geometric fallback uses the same orientation, rather than world winding.
    """
    world = world.copy()
    lengths = np.linalg.norm(world, axis=2)
    invalid = (lengths <= 1e-12) | ~np.isfinite(lengths)
    count = int(invalid.sum())
    if not count:
        return world, 0
    affected = invalid.any(axis=1)
    fallback = polygon_world[affected].copy()
    length = np.linalg.norm(fallback, axis=1)
    missing = (length <= 1e-12) | ~np.isfinite(length)
    if missing.any():
        t = triangles[affected][missing]
        fallback[missing] = orientation*np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])
        length = np.linalg.norm(fallback, axis=1)
    if (length <= 0).any() or not np.isfinite(length).all():
        raise ValueError(f"Cannot recover corner normals from degenerate face: {name}")
    fallback /= length[:,None]
    selected = world[affected]
    mask = invalid[affected]
    selected[mask] = np.broadcast_to(fallback[:,None,:], selected.shape)[mask]
    world[affected] = selected
    return world, count


def _normal_array(source, metadata, groups, override, *, repairs=None):
    """Recover evaluated corner shading normals in the original face order."""
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    dg = bpy.context.evaluated_depsgraph_get()
    tri = np.load(metadata/"triangles.npy", mmap_mode="r", allow_pickle=False)
    loop_tri = np.load(metadata/"loop_triangle.npy", mmap_mode="r", allow_pickle=False)
    if tri.shape != (len(loop_tri), 3, 3):
        raise ValueError("Invalid source triangle metadata")
    corner = np.empty((len(tri), 3, 3), dtype=np.float32)
    objects = {}
    for g in groups:
        objects.setdefault(g["object"], []).append(g)
    if set(override)-set(objects):
        raise ValueError(f"Unmatched SAGE objects: {sorted(set(override)-set(objects))[:8]}")
    params = []
    for g in groups:
        m, r = override[g["object"]] if g["object"] in override else _blender_material(g["material"])
        params.append(dict(object=g["object"], material=g["material"], faces=g["faces"],
                           metallic=m, roughness=r, source="sage_layout" if g["object"] in override else "blend"))
    for name, object_groups in objects.items():
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Missing original mesh object: {name}")
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=dg)
        try:
            mesh.calc_loop_triangles()
            vertices = np.empty((len(mesh.vertices), 3), np.float64)
            mesh.vertices.foreach_get("co", vertices.ravel())
            matrix = np.array(evaluated.matrix_world, dtype=np.float64)
            vertices = vertices@matrix[:3,:3].T+matrix[:3,3]
            inverse = np.linalg.inv(matrix[:3,:3])
            indices = np.empty((len(mesh.loop_triangles),3), np.int32)
            mesh.loop_triangles.foreach_get("vertices", indices.ravel())
            loops = np.empty_like(indices)
            mesh.loop_triangles.foreach_get("loops", loops.ravel())
            normals = np.empty((len(mesh.corner_normals),3), np.float32)
            mesh.corner_normals.foreach_get("vector", normals.ravel())
            world = normals.astype(np.float64)@inverse
            length = np.linalg.norm(world, axis=1)
            valid = (length > 1e-12) & np.isfinite(length)
            world[valid] /= length[valid,None]
            polygon = np.empty((len(mesh.polygons),3), np.float64)
            mesh.polygons.foreach_get("normal", polygon.ravel())
            polygon = polygon@inverse
            polygon_ids = np.empty(len(mesh.loop_triangles), np.int32)
            mesh.loop_triangles.foreach_get("polygon_index", polygon_ids)
            repaired = 0
            for g in object_groups:
                first, last = g["faces"]
                ids = loop_tri[first:last]
                if not np.allclose(vertices[indices[ids]], tri[first:last], atol=1e-9, rtol=1e-9):
                    raise ValueError(f"Triangle correspondence changed: {name}")
                fixed, count = _repair_corner_normals(
                    world[loops[ids]], polygon[polygon_ids[ids]], tri[first:last],
                    np.sign(np.linalg.det(matrix[:3,:3])), name)
                corner[first:last] = fixed
                repaired += count
            if repairs is not None and repaired:
                repairs.append(dict(object=name, repaired_triangle_corners=repaired))
        finally:
            evaluated.to_mesh_clear()
    return corner, params


def attach(initialization, output, table_path, *, source=None, sage_layout=None, chunk=65536,
           progress=None):
    """Attach PBR to an immutable TexMesh2GS initialization."""
    tick = time.perf_counter()
    init, output = Path(initialization).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    report = json.loads((init/"report.json").read_text(encoding="utf-8"))
    source = Path(source or report["source"]).resolve(strict=True)
    if digest(source) != report["source_sha256"]:
        raise ValueError("Source Mesh SHA256 differs from initialization")
    geometry = init/"model.ply"
    if digest(geometry) != report["model_sha256"]:
        raise ValueError("Initialization model SHA256 differs from report")
    rows = _load_sh0(geometry)
    md = init/"surface_metadata"
    groups = json.loads((md/"groups.json").read_text(encoding="utf-8"))
    faces = np.load(md/"face.npy", mmap_mode="r", allow_pickle=False)
    bary = np.load(md/"barycentric.npy", mmap_mode="r", allow_pickle=False)
    chart = np.load(md/"chart.npy", mmap_mode="r", allow_pickle=False)
    triangles = np.load(md/"triangles.npy", mmap_mode="r", allow_pickle=False)
    if (len(rows) != len(faces) or bary.shape != (len(rows),2) or
            faces.min() < 0 or faces.max() >= len(chart)):
        raise ValueError("Invalid point-to-Mesh mapping")
    cursor = 0
    for i,g in enumerate(groups):
        lo,hi = g["faces"]
        if lo != cursor or hi < lo or not np.all(chart[lo:hi] == i):
            raise ValueError("Invalid material group partition")
        cursor = hi
    if cursor != len(chart):
        raise ValueError("Material groups do not cover all faces")
    override = sage_materials(sage_layout) if sage_layout else {}
    normal_repairs = []
    corners, params = _normal_array(source, md, groups, override, repairs=normal_repairs)
    mat = np.asarray([(g["metallic"], g["roughness"]) for g in params], np.float32)
    table_path = Path(table_path).resolve(strict=True)
    table = TransferTable.load(table_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.pbr-", dir=output.parent) as tmp:
        stage = Path(tmp)/"bundle"
        stage.mkdir()
        shutil.copyfile(geometry, stage/"base_model.ply")
        shutil.copyfile(table_path, stage/"transfer.npz")
        payload = open_memmap(stage/"materials.npy", mode="w+", dtype=MATERIAL_DTYPE, shape=(len(rows),))
        ranges = dict(metallic_min=1., metallic_max=0., roughness_min=1., roughness_max=0.)
        for i in range(0,len(rows),chunk):
            sl = slice(i,min(i+chunk,len(rows)))
            b = np.asarray(bary[sl],np.float64)
            b = np.column_stack((b,1-b.sum(1)))
            if not np.isfinite(b).all() or b.min() < -1e-5 or b.max() > 1+1e-5:
                raise ValueError("Invalid Gaussian barycentric coordinates")
            b = b.clip(0,1)
            b /= b.sum(1,keepdims=True)
            ids = faces[sl]
            center = np.einsum("ni,nij->nj", b, triangles[ids])
            xyz = np.column_stack([rows[k][sl] for k in "xyz"])
            if not np.allclose(center, xyz, atol=1e-6, rtol=1e-6):
                raise ValueError("Gaussian center and source barycentric mapping disagree")
            n = np.einsum("ni,nij->nj", b, corners[ids])
            length = np.linalg.norm(n,axis=1)
            if (length<1e-12).any():
                raise ValueError("Degenerate interpolated normal")
            c = np.column_stack([rows[f"f_dc_{k}"][sl] for k in range(3)])*SH_C0+.5
            m,r = mat[chart[ids]].T
            payload["base_color"][sl] = srgb_to_linear(c.clip(0,1))
            payload["metallic"][sl] = m
            payload["roughness"][sl] = r
            payload["normal"][sl] = n/length[:,None]
            ranges["metallic_min"] = min(ranges["metallic_min"], float(m.min()))
            ranges["metallic_max"] = max(ranges["metallic_max"], float(m.max()))
            ranges["roughness_min"] = min(ranges["roughness_min"], float(r.min()))
            ranges["roughness_max"] = max(ranges["roughness_max"], float(r.max()))
            if progress:
                progress(sl.stop, len(rows))
        payload.flush()
        del payload
        (stage/"material_groups.json").write_text(json.dumps(params, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        # Retain the exact original face, UV, barycentric and geometry records.
        shutil.copytree(md, stage/"surface_metadata")
        files = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        if files["base_model.ply"] != report["model_sha256"] or digest(source) != report["source_sha256"]:
            raise ValueError("Source changed during PBR extraction")
        manifest = dict(schema=BUNDLE_SCHEMA, source=str(source), source_sha256=report["source_sha256"],
                        initialization=str(init), model_sha256=report["model_sha256"], count=len(rows),
                        material_source="original_sage_layout_plus_blend" if sage_layout else "blend",
                        sage_layout=str(Path(sage_layout).resolve()) if sage_layout else None,
                        sage_layout_sha256=digest(sage_layout) if sage_layout else None,
                        sage_objects_restored=len(override), material_groups=len(groups),
                        material_ranges=ranges, transfer_schema=SCHEMA, degree_in=table.degree_in,
                        degree_out=table.degree_out, backface=table.backface,
                        base_color="linear RGB recovered from SH0 area-integrated sRGB",
                        normal="interpolated evaluated Mesh corner normals in world coordinates",
                        normal_repair_policy="invalid corners: polygon normal, then oriented geometric triangle normal",
                        normal_repairs=normal_repairs,
                        transfer_storage="canonical-normal four-basis LUT + per-Gaussian material/normal",
                        files_sha256=files, seconds=time.perf_counter()-tick)
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return manifest


def relight(bundle, light_path, output, *, device="cpu", chunk=8192, verify=True, local_light=False,
            progress=None):
    """Recompute standard 3DGS SH fields without accessing Mesh or Blender."""
    tick = time.perf_counter()
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    report_path = output.with_suffix(output.suffix+".json")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    info = json.loads((bundle/"manifest.json").read_text(encoding="utf-8"))
    if info["schema"] != BUNDLE_SCHEMA:
        raise ValueError("Unsupported PBR bundle")
    if verify:
        for name in ("base_model.ply", "materials.npy", "transfer.npz"):
            if digest(bundle/name) != info["files_sha256"][name]:
                raise ValueError(f"Bundle hash mismatch: {name}")
    rows = _load_sh0(bundle/"base_model.ply")
    pbr = np.load(bundle/"materials.npy", mmap_mode="r", allow_pickle=False)
    if len(rows) != info["count"] or pbr.shape != rows.shape or pbr.dtype != MATERIAL_DTYPE:
        raise ValueError("PBR payload does not match geometry")
    table = TransferTable.load(bundle/"transfer.npz")
    if local_light:
        incident = np.load(light_path, mmap_mode="r", allow_pickle=False)
        if incident.shape != (len(rows),(table.degree_in+1)**2,3):
            raise ValueError("Local light must contain one incident SH vector per Gaussian")
        light = None
    else:
        incident = None
        light = load_light(light_path, table.degree_in)
    evaluator = TransferEvaluator(table, light, device)
    degree = table.degree_out
    # Standard 3DGS evaluates the SH with camera-to-point, opposite to
    # the outgoing direction used in the BRDF. Y_l(-w)=(-1)^l Y_l(w).
    parity = np.repeat([(-1)**l for l in range(degree+1)], [2*l+1 for l in range(degree+1)])
    k = (degree+1)**2
    output.parent.mkdir(parents=True, exist_ok=True)
    compute_seconds = 0.
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.relight-", dir=output.parent) as tmp:
        stage = Path(tmp)/"model.ply"
        out = _new_ply(stage,len(rows),degree)
        for i in range(0,len(rows),chunk):
            sl = slice(i,min(i+chunk,len(rows)))
            a = pbr[sl]
            t = time.perf_counter()
            coeff = evaluator(a["base_color"],a["metallic"],a["roughness"],a["normal"],
                              incident=incident[sl] if incident is not None else None)
            compute_seconds += time.perf_counter()-t
            if not np.isfinite(coeff).all():
                raise ValueError("Nonfinite SH coefficient")
            coeff *= parity[None,:,None]
            coeff[:,0,:] -= .5/SH_C0
            block = np.empty(len(a), dtype=out.dtype)
            for name in ATTRIBUTES:
                if not name.startswith("f_dc_"):
                    block[name] = rows[name][sl]
            for c in range(3):
                block[f"f_dc_{c}"] = coeff[:,0,c]
                for j in range(1,k):
                    block[f"f_rest_{c*(k-1)+j-1}"] = coeff[:,j,c]
            out[sl] = block
            if progress:
                progress(sl.stop, len(rows))
        out.flush()
        del out
        report = dict(schema=SCHEMA, count=len(rows), degree=degree, device=device,
                      bundle=str(bundle), bundle_manifest_sha256=digest(bundle/"manifest.json"),
                      base_model_sha256=info["model_sha256"], light=str(Path(light_path).resolve()),
                      light_sha256=digest(light_path), output_sha256=digest(stage), color_space="linear",
                      encoding="standard 3DGS SH, camera-to-point, DC offset 0.5, channel-major f_rest",
                      seconds=time.perf_counter()-tick, transfer_compute_seconds=compute_seconds,
                      illumination=("externally supplied per-point incident SH field" if local_light else
                                    "shared distant incident SH field; no scene-dependent occlusion/indirect terms"))
        stage.rename(output)
        report_path.write_text(json.dumps(report,indent=2)+"\n")
    return report
