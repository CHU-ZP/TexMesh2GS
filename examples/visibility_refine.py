"""Experimental second pass for opaque SH0 exports, using PyTorch, gsplat and Warp.

Usage: python -m examples.visibility_refine INPUT_DIRECTORY NEW_DIRECTORY

Requires a standard TexMesh2GS SH0 initialization with surface_metadata,
CUDA, PyTorch, gsplat 1.5.3 and Warp. Cameras are generated from the mesh.
The second pass never changes the input. Children inherit the original
color rather than re-sampling textures. Thresholds are empirical and are
calibrated for the fixed probe count and resolution below.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import warp as wp

from mesh2gaussian.io import _write_ply_header, digest
from mesh2gaussian.pbr_bundle import _load_sh0

LOCATIONS = 24
SIDE = 192
TILE = 8
SHRINK = 0.55


@wp.kernel
def scan(mesh: wp.uint64, eyes: wp.array(dtype=wp.vec3),
         rays: wp.array(dtype=wp.vec3), far: float, depths: wp.array2d(dtype=float)):
    i, j = wp.tid()
    hit = wp.mesh_query_ray(mesh, eyes[i], rays[j], far)
    depths[i, j] = wp.where(hit.result, hit.t, far)


@wp.kernel
def attribute(mesh: wp.uint64, eye: wp.vec3, right: wp.vec3, down: wp.vec3, forward: wp.vec3,
              far: float, side: int, tile_size: int,
              offsets: wp.array(dtype=int), entries: wp.array(dtype=int),
              projected: wp.array(dtype=wp.vec2), conics: wp.array(dtype=wp.vec3),
              opacities: wp.array(dtype=float), index: wp.array(dtype=int),
              centers: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
              faces: wp.array(dtype=int), opaque: wp.array(dtype=int),
              evidence: wp.array2d(dtype=float)):
    x, y = wp.tid()
    px = float(x) + 0.5
    py = float(y) + 0.5
    ray = wp.normalize(forward + right * (2.0 * px / float(side) - 1.0)
                       + down * (2.0 * py / float(side) - 1.0))
    hit = wp.mesh_query_ray(mesh, eye, ray, far)
    if not hit.result or opaque[hit.face] == 0:
        return
    surface = eye + hit.t * ray
    tile = (y // tile_size) * (side // tile_size) + x // tile_size
    stop = entries.shape[0]
    if tile + 1 < offsets.shape[0]:
        stop = offsets[tile + 1]
    transmittance = float(1.0)
    for j in range(offsets[tile], stop):
        k = entries[j]
        delta = projected[k] - wp.vec2(px, py)
        a = conics[k]
        power = (a[0] * delta[0] * delta[0] + a[2] * delta[1] * delta[1]) * 0.5 + a[1] * delta[0] * delta[1]
        if power < 0.0:
            continue
        alpha = wp.min(0.999, opacities[k] * wp.exp(-power))
        if alpha < 0.0039215686:
            continue
        remainder = transmittance * (1.0 - alpha)
        if remainder <= 1.0e-4:
            break
        g = index[k]
        face = faces[g]
        if opaque[face] == 0:
            break
        n = normals[g]
        weight = transmittance * alpha
        # Measure distance from the mesh hit to the splat plane. A single
        # triangle ID would falsely penalize neighbours on a flat surface.
        offset = wp.dot(centers[g] - surface, n)
        tolerance = wp.max(0.000001 * far, hit.t * 0.08 / float(side))
        if face == hit.face or wp.abs(offset) <= tolerance:
            wp.atomic_add(evidence, g, 0, weight)
        elif wp.abs(wp.dot(n, hit.normal)) > 0.95 and offset * wp.dot(n, ray) > 0.0:
            wp.atomic_add(evidence, g, 1, weight)
        transmittance = remainder


@wp.func
def cover_distance(mesh: wp.uint64, point: wp.vec3, normal: wp.vec3, eps: float,
                   limit: float, opaque: wp.array(dtype=int)):
    hit = wp.mesh_query_ray(mesh, point + eps * normal, normal, limit)
    if hit.result and opaque[hit.face] != 0 and wp.abs(wp.dot(hit.normal, normal)) > 0.97:
        return hit.t + eps
    return float(0.0)


@wp.kernel
def contacts(mesh: wp.uint64, centers: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.vec4),
             scales: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
             faces: wp.array(dtype=int), opaque: wp.array(dtype=int), eps: float, reach: float,
             result: wp.array(dtype=int)):
    i = wp.tid()
    if opaque[faces[i]] == 0:
        return
    n = normals[i]
    p = centers[i]
    scale = scales[i]
    limit = wp.min(reach, scale[0] * 32.0)
    front = cover_distance(mesh, p, n, eps, limit, opaque)
    back = cover_distance(mesh, p, -n, eps, limit, opaque)
    if front == 0.0 and back == 0.0:
        return
    result[i] = 1
    if front == 0.0 or back == 0.0 or wp.min(front, back) > scale[0] * 5.0:
        return
    result[i] = 2
    r = rotations[i]
    q = wp.quat(r[1], r[2], r[3], r[0])
    u = wp.quat_rotate(q, wp.vec3(scale[0], 0.0, 0.0))
    v = wp.quat_rotate(q, wp.vec3(0.0, scale[1], 0.0))
    # Test the footprint in the plane of each covering sheet, not just its center.
    for j in range(8):
        angle = 0.78539816339 * float(j)
        sample = p + 3.34 * (wp.cos(angle) * u + wp.sin(angle) * v)
        pos = cover_distance(mesh, sample, n, eps, limit, opaque)
        neg = cover_distance(mesh, sample, -n, eps, limit, opaque)
        if pos == 0.0 or neg == 0.0:
            return
        if wp.abs(pos - front) > scale[0] * 0.5 or wp.abs(neg - back) > scale[0] * 0.5:
            return
    result[i] = 3


def sphere(count):
    i = np.arange(count, dtype=np.float64)
    z = 1 - 2 * (i + 0.5) / count
    radius = np.sqrt(1 - z * z)
    phi = i * 2.399963229728653
    return np.stack((radius * np.cos(phi), radius * np.sin(phi), z), axis=1)


def view_positions(mesh, extent, diagonal, count):
    # Keep separated viewpoints in large air pockets, including rooms.
    unit = np.arange(1, 4097)[:, None] * np.array([0.81917251, 0.67104361, 0.54970047])
    candidates = ((unit % 1.0) - 0.5) * extent
    rays = sphere(64)
    depths = wp.empty((len(candidates), len(rays)), dtype=float, device=mesh.device)
    wp.launch(scan, dim=depths.shape, device=mesh.device, inputs=[
        mesh.id, wp.array(candidates, dtype=wp.vec3, device=mesh.device),
        wp.array(rays, dtype=wp.vec3, device=mesh.device), diagonal, depths])
    d = depths.numpy()
    clearance = d.min(axis=1)
    valid = (clearance > 0.08 * np.median(d, axis=1)) & ((d < diagonal).mean(axis=1) >= 0.6)
    points = candidates[valid]
    distance = clearance[valid]
    nearest = np.full(len(points), np.inf)
    for _ in range(min(count, len(points))):
        i = distance.argmax()
        eye = points[i]
        for direction in np.eye(3):
            yield eye, direction
            yield eye, -direction
        nearest = np.minimum(nearest, np.linalg.norm(points - eye, axis=1))
        distance = nearest
    for direction in sphere(12):
        yield -direction * diagonal * 0.78, direction


def as_cuda(a):
    import torch

    return torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=torch.float32)


def measure(base, rows, faces, count, side):
    import torch
    from gsplat import rasterization

    meta = base / "surface_metadata"
    triangles = np.load(meta / "triangles.npy", mmap_mode="r")
    groups = json.loads((meta / "groups.json").read_text(encoding="utf-8"))
    opaque = np.zeros(len(triangles), np.int32)
    cursor = 0
    for g in groups:
        lo, hi = g["faces"]
        if lo != cursor or hi < lo or hi > len(triangles):
            raise ValueError("Invalid material group partition")
        cursor = hi
        opaque[lo:hi] = g["alpha"] >= 0.999 and not g["alpha_linked"]
    if cursor != len(triangles):
        raise ValueError("Material groups do not cover the mesh")
    if faces.shape != (len(rows),) or faces.min() < 0 or faces.max() >= len(triangles):
        raise ValueError("Inconsistent source-triangle metadata")
    lower = triangles.min(axis=(0, 1))
    upper = triangles.max(axis=(0, 1))
    origin = (lower + upper) / 2
    diagonal = float(np.linalg.norm(upper - lower))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Invalid scene extent")
    device = f"cuda:{torch.cuda.current_device()}"
    mesh = wp.Mesh(points=wp.array(triangles.reshape(-1, 3) - origin, dtype=wp.vec3, device=device),
                   indices=wp.array(np.arange(triangles.size // 3, dtype=np.int32), device=device))
    sources = wp.array(faces, dtype=int, device=device)
    opaque = wp.array(opaque, dtype=int, device=device)
    raw = rows.view(np.float32).reshape(-1, 17)
    centers = as_cuda(raw[:, :3] - origin)
    normals = as_cuda(raw[:, 3:6])
    rotations = torch.nn.functional.normalize(as_cuda(raw[:, 13:17]), dim=1)
    scales = as_cuda(raw[:, 10:13]).exp()
    opacity = as_cuda(raw[:, 9]).sigmoid()
    contact = wp.zeros(len(rows), dtype=int, device=device)
    evidence = wp.zeros((len(rows), 2), dtype=float, device=device)
    positions = wp.from_torch(centers, dtype=wp.vec3)
    directions = wp.from_torch(normals, dtype=wp.vec3)
    torch.cuda.synchronize()
    wp.launch(contacts, dim=len(rows), device=device, inputs=[
        mesh.id, positions, wp.from_torch(rotations, dtype=wp.vec4),
        wp.from_torch(scales, dtype=wp.vec3), directions, sources, opaque,
        0.000002 * diagonal, 0.06 * diagonal, contact])
    half = side / 2
    K = as_cuda([[half, 0, half], [0, half, half], [0, 0, 1]])
    probes = list(view_positions(mesh, upper - lower, diagonal, count))
    zero = torch.zeros((len(rows), 3), device="cuda")
    for eye, forward in probes:
        right = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        view = np.eye(4)
        view[:3, :3] = [right, down, forward]
        view[:3, 3] = -view[:3, :3] @ eye
        _, _, proj = rasterization(centers, rotations, scales, opacity, zero, as_cuda(view)[None],
                                   K[None], side, side, near_plane=diagonal * 1e-5,
                                   far_plane=diagonal * 2, packed=True, eps2d=0.05, tile_size=TILE)
        if not proj["flatten_ids"].numel():
            continue
        args = [wp.from_torch(proj["isect_offsets"].flatten()),
                wp.from_torch(proj["flatten_ids"]), wp.from_torch(proj["means2d"], dtype=wp.vec2),
                wp.from_torch(proj["conics"], dtype=wp.vec3), wp.from_torch(proj["opacities"]),
                wp.from_torch(proj["gaussian_ids"].int())]
        wp.launch(attribute, dim=(side, side), device=device, stream=wp.stream_from_torch(),
                  inputs=[mesh.id, wp.vec3(*eye), wp.vec3(*right), wp.vec3(*down), wp.vec3(*forward),
                          2 * diagonal, side, TILE, *args, positions, directions, sources, opaque, evidence])
    torch.cuda.synchronize()
    return evidence.numpy(), contact.numpy(), len(probes)


def select(evidence, contact, faces):
    good, leak = evidence.T
    mass = np.bincount(faces, weights=good)
    conflict = np.bincount(faces, weights=leak)
    counts = np.bincount(faces)
    # Protect a side that no probe saw clearly. A large leak on a poorly
    # observed face is a reason to subdivide, not evidence of occlusion.
    seen = ((mass >= 32) | (conflict >= 256))[faces]
    covered = (contact == 3) & (good < 0.01 + 0.05 * leak)
    behind = (contact >= 2) & (leak > 0.05) & (leak > 5 * good)
    remove = seen & (covered | behind)
    shrink = seen & (contact == 1) & (good > 0.03) & (leak > good + 0.05)
    missed = (mass < 0.02 * counts) & (conflict > 128)
    # Keep both sides when most centers on this face have free space on one side.
    enclosed = np.bincount(faces, weights=(contact >= 2))
    exposed = (missed & (enclosed < 0.5 * counts))[faces]
    remove[exposed] = False
    shrink[(mass < 0.02 * counts)[faces]] = False
    split = exposed & (contact > 0) & (leak > 0.1)
    # Each replacement adds eight rows. Bound extra memory even for dense scenes.
    limit = int(len(faces) * 0.035 / 8)
    ids = np.flatnonzero(split)
    if len(ids) > limit:
        split[ids[np.argsort(-leak[ids], kind="stable")[limit:]]] = False
    return remove, shrink, split


def subdivide(md, rows, faces, split):
    """Replace an interior patch by nine smaller splats on the same triangle."""
    from scipy.spatial.transform import Rotation

    ids = np.flatnonzero(split)
    if not len(ids):
        return ids, np.empty(0, dtype=rows.dtype), np.empty((0, 2), np.float64)
    triangles = np.load(md / "triangles.npy", mmap_mode="r")[faces[ids]].astype(np.float64)
    bary = np.load(md / "barycentric.npy", mmap_mode="r")[ids]
    raw = rows[ids].view(np.float32).reshape(-1, 17)
    basis = Rotation.from_quat(raw[:, [14, 15, 16, 13]]).as_matrix()[:, :, :2]
    axes = basis * np.exp(raw[:, None, 10:12])
    grid = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    edges = triangles[:, :2] - triangles[:, 2:]
    # Convert offsets in the tangent plane to source barycentric coordinates.
    uv = bary[:, None, :] + 0.58 * (grid @ axes.transpose(0, 2, 1) @ np.linalg.pinv(edges))
    weights = np.concatenate([uv, 1 - uv.sum(axis=2, keepdims=True)], axis=2)
    valid = (weights >= 0).all(axis=(1, 2))
    ids = ids[valid]
    xyz = weights[valid] @ triangles[valid]
    children = np.repeat(rows[ids], 9)
    data = children.view(np.float32).reshape(-1, 17)
    data[:, :3] = xyz.reshape(-1, 3)
    data[:, 10:12] += np.log(0.39)
    return ids, children, uv[valid].reshape(-1, 2)


def write_output(base, destination, rows, faces, source, remove, shrink, split, probes, elapsed, total):
    if destination.exists():
        raise FileExistsError(destination)
    start = time.perf_counter()
    ids, children, uv = subdivide(base / "surface_metadata", rows, faces, split)
    keep = ~remove
    keep[ids] = False
    count = int(keep.sum()) + len(children)
    if count == 0:
        raise ValueError("Filter would remove every Gaussian")
    md = base / "surface_metadata"
    with tempfile.TemporaryDirectory(prefix="visibility-") as tmp:
        stage = Path(tmp)
        model = stage / "model.ply"
        target = _write_ply_header(model, count)
        cursor = 0
        for lo in range(0, len(rows), 262144):
            sl = slice(lo, lo + 262144)
            block = rows[sl][keep[sl]]
            selected = shrink[sl][keep[sl]]
            for key in ("scale_0", "scale_1"):
                block[key][selected] += np.log(SHRINK)
            target[cursor:cursor + len(block)] = block
            cursor += len(block)
        target[cursor:] = children
        target.flush()
        del target
        out_md = stage / "surface_metadata"
        out_md.mkdir()
        for name in ("face.npy", "barycentric.npy", "boundary.npy"):
            array = np.load(md / name, mmap_mode="r")
            if len(array) != len(rows):
                raise ValueError(f"Incorrect record count in {name}")
            extra = uv if name == "barycentric.npy" else np.repeat(array[ids], 9)
            np.save(out_md / name, np.concatenate([array[keep], extra.astype(array.dtype)]))
        for name in ("chart.npy", "triangles.npy", "loop_triangle.npy", "uv.npy", "groups.json"):
            shutil.copyfile(md / name, out_md / name)
        report = {k: source[k] for k in ("source", "source_sha256", "triangles")}
        report.update(status="complete", method="visibility_refine", version=1,
                      parent_model_sha256=source["model_sha256"], model_sha256=digest(model),
                      gaussians=count, input_gaussians=len(rows), removed=int(remove.sum()),
                      shrunk=int(shrink.sum()), subdivided=len(ids),
                      tangent_scale=SHRINK, probes=probes,
                      probe_resolution=SIDE, camera_input=False, device="cuda",
                      implementation_sha256=digest(__file__))
        # Copy sequentially so the destination can be an object storage mount.
        # Publish the completion report only after all payloads are closed.
        destination.mkdir(parents=True)
        shutil.copytree(out_md, destination / "surface_metadata", copy_function=shutil.copyfile)
        shutil.copyfile(model, destination / "model.ply")
        report["timings_seconds"] = dict(measure=elapsed, export=time.perf_counter() - start,
                                         total=time.perf_counter() - total)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def refine(base, destination):
    base, destination = Path(base), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    import torch

    total = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    source = json.loads((base / "report.json").read_text(encoding="utf-8"))
    if digest(base / "model.ply") != source["model_sha256"]:
        raise ValueError("Source PLY does not match report.json")
    rows = _load_sh0(base / "model.ply")
    faces = np.load(base / "surface_metadata/face.npy")
    start = time.perf_counter()
    with torch.no_grad():
        evidence, contact, n = measure(base, rows, faces, LOCATIONS, SIDE)
    elapsed = time.perf_counter() - start
    remove, shrink, split = select(evidence, contact, faces)
    return write_output(base, destination, rows, faces, source, remove, shrink, split, n, elapsed, total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initialization", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(refine(args.initialization, args.output), indent=2))
