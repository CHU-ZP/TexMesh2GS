"""Scene-wide visibility refinement of opaque surface samples on CPU and CUDA."""
from dataclasses import dataclass
import time

import numpy as np
import warp as wp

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
              opacities: wp.array(dtype=float),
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
        face = faces[k]
        if opaque[face] == 0:
            break
        n = normals[k]
        weight = transmittance * alpha
        # Measure distance from the mesh hit to the splat plane. A single
        # triangle ID would falsely penalize neighbours on a flat surface.
        offset = wp.dot(centers[k] - surface, n)
        tolerance = wp.max(0.000001 * far, hit.t * 0.08 / float(side))
        if face == hit.face or wp.abs(offset) <= tolerance:
            wp.atomic_add(evidence, k, 0, weight)
        elif wp.abs(wp.dot(n, hit.normal)) > 0.95 and offset * wp.dot(n, ray) > 0.0:
            wp.atomic_add(evidence, k, 1, weight)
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


@wp.kernel
def project(centers: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.vec4),
            scales: wp.array(dtype=wp.vec3), opacity: wp.array(dtype=float),
            eye: wp.vec3, right: wp.vec3, down: wp.vec3, forward: wp.vec3, diagonal: float,
            projected: wp.array(dtype=wp.vec2), conics: wp.array(dtype=wp.vec3),
            depths: wp.array(dtype=float), boxes: wp.array(dtype=wp.vec4i),
            counts: wp.array(dtype=wp.int64)):
    i = wp.tid()
    counts[i] = wp.int64(0)
    v = centers[i] - eye
    z = wp.dot(v, forward)
    if z < 1.e-5 * diagonal or z > 2.0 * diagonal or opacity[i] <= 1.0 / 255.0:
        return
    x = wp.dot(v, right) / z
    y = wp.dot(v, down) / z
    focal = 0.5 * float(SIDE)
    px = focal * (1.0 + x)
    py = focal * (1.0 + y)

    # Project the two rows of the perspective Jacobian into the ellipsoid's
    # local frame. Their scaled dot products give the 2D covariance.
    r = rotations[i]
    q = wp.quat(r[1], r[2], r[3], r[0])
    dx = (right - wp.clamp(x, -1.3, 1.3) * forward) * (focal / z)
    dy = (down - wp.clamp(y, -1.3, 1.3) * forward) * (focal / z)
    u = wp.cw_mul(wp.quat_rotate_inv(q, dx), scales[i])
    w = wp.cw_mul(wp.quat_rotate_inv(q, dy), scales[i])
    a = wp.dot(u, u) + 0.05
    b = wp.dot(u, w)
    c = wp.dot(w, w) + 0.05
    det = a * c - b * b
    if det <= 0.0:
        return
    radius = wp.min(3.33, wp.sqrt(2.0 * wp.log(255.0 * opacity[i])))
    rx = wp.ceil(radius * wp.sqrt(a))
    ry = wp.ceil(radius * wp.sqrt(c))
    size = float(SIDE)
    step = float(TILE)
    x0 = int(wp.floor(wp.clamp(px - rx, 0.0, size) / step))
    y0 = int(wp.floor(wp.clamp(py - ry, 0.0, size) / step))
    x1 = int(wp.ceil(wp.clamp(px + rx, 0.0, size) / step))
    y1 = int(wp.ceil(wp.clamp(py + ry, 0.0, size) / step))
    if x0 >= x1 or y0 >= y1:
        return
    projected[i] = wp.vec2(px, py)
    conics[i] = wp.vec3(c, -b, a) / det
    depths[i] = z
    boxes[i] = wp.vec4i(x0, y0, x1, y1)
    counts[i] = wp.int64((x1 - x0) * (y1 - y0))


@wp.kernel
def bin_tiles(boxes: wp.array(dtype=wp.vec4i), depth_bits: wp.array(dtype=int),
              counts: wp.array(dtype=wp.int64), ends: wp.array(dtype=wp.int64),
              keys: wp.array(dtype=wp.int64), entries: wp.array(dtype=int)):
    i = wp.tid()
    if counts[i] == wp.int64(0):
        return
    rect = boxes[i]
    k = int(ends[i] - counts[i])
    for y in range(rect[1], rect[3]):
        for x in range(rect[0], rect[2]):
            # All visible depths are positive, so their IEEE bits sort in depth order.
            tile = y * (SIDE // TILE) + x
            keys[k] = (wp.int64(tile) << wp.int64(32)) + wp.int64(depth_bits[i])
            entries[k] = i
            k += 1


@wp.kernel
def tile_offsets(keys: wp.array(dtype=wp.int64), length: int, offsets: wp.array(dtype=int)):
    tile = wp.tid()
    lo = int(0)
    hi = length
    lower = wp.int64(tile) << wp.int64(32)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < lower:
            lo = mid + 1
        else:
            hi = mid
    offsets[tile] = lo


def opaque_faces(groups, count, masks):
    opaque = np.zeros(count, np.int32)
    cursor = 0
    for group in groups:
        lo, hi = group["faces"]
        if lo != cursor or hi < lo or hi > count:
            raise ValueError("Invalid material group partition")
        factor, path = masks.get(group["material"], (1., None))
        opaque[lo:hi] = (group["alpha"] >= .999 and not group["alpha_linked"]
                         and factor >= .999 and not path)
        cursor = hi
    if cursor != count:
        raise ValueError("Material groups do not cover the mesh")
    return opaque


def measure(triangles, opaque, rows, faces, device, progress=None):
    """Accumulate correct and leaking contributions, retaining only one view at a time."""
    lower = triangles.min(axis=(0, 1))
    upper = triangles.max(axis=(0, 1))
    origin = (lower + upper) / 2
    diagonal = float(np.linalg.norm(upper - lower))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Invalid scene extent")
    if progress:
        progress("Checking nearby surfaces")
    n = len(rows)

    def array(data, dtype):
        return wp.array(data, dtype=dtype, device=device)

    def empty(dtype):
        return wp.empty(n, dtype=dtype, device=device)

    mesh = wp.Mesh(points=array((triangles.reshape(-1, 3) - origin).astype(np.float32), wp.vec3),
                   indices=array(np.arange(triangles.size // 3, dtype=np.int32), int))
    sources = array(faces, int)
    materials = array(opaque, int)
    # The first six fields and last eight fields are common to SH0 and SH3.
    raw = rows.view(np.float32).reshape(n, -1)
    centers = array((raw[:, :3] - origin).astype(np.float32), wp.vec3)
    normals = array(np.ascontiguousarray(raw[:, 3:6]), wp.vec3)
    quat = np.ascontiguousarray(raw[:, -4:])
    rotations = array(quat / np.linalg.norm(quat, axis=1, keepdims=True), wp.vec4)
    del quat
    scales = array(np.exp(raw[:, -7:-4]), wp.vec3)
    contact = wp.zeros(n, dtype=int, device=device)
    wp.launch(contacts, dim=n, device=device, inputs=[
        mesh.id, centers, rotations, scales, normals, sources, materials,
        0.000002 * diagonal, 0.06 * diagonal, contact])
    contact = contact.numpy()
    if not contact.any():
        return None, contact, 0

    probes = list(view_positions(mesh, upper - lower, diagonal, LOCATIONS))
    opacity = array(1. / (1. + np.exp(-raw[:, -8])), float)
    evidence = wp.zeros((n, 2), dtype=float, device=device)
    projected, conics = empty(wp.vec2), empty(wp.vec3)
    depths, boxes = empty(float), empty(wp.vec4i)
    counts, ends = empty(wp.int64), empty(wp.int64)
    offsets = wp.empty((SIDE // TILE)**2 + 1, dtype=int, device=device)
    capacity = 0
    for view, (eye, forward) in enumerate(probes):
        if progress and view % 4 == 0:
            progress("Checking visibility", view, len(probes))
        right = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
        right /= np.linalg.norm(right)
        camera = [wp.vec3(*v) for v in (eye, right, np.cross(forward, right), forward)]
        wp.launch(project, dim=n, device=device, inputs=[
            centers, rotations, scales, opacity, *camera, diagonal, projected, conics,
            depths, boxes, counts])
        wp.utils.array_scan(counts, ends)
        size = int(ends[n-1:n].numpy()[0])
        if size == 0:
            continue
        if size > capacity:
            if size >= 2**30:
                raise ValueError("Too many projected tile intersections for one visibility view")
            if capacity:
                del keys, entries
            capacity = min(2**30 - 1, size + size // 4)
            keys = wp.empty(2 * capacity, dtype=wp.int64, device=device)
            entries = wp.empty(2 * capacity, dtype=int, device=device)
        wp.launch(bin_tiles, dim=n, device=device, inputs=[
            boxes, depths.view(wp.int32), counts, ends, keys, entries])
        wp.utils.radix_sort_pairs(keys, entries, size)
        wp.launch(tile_offsets, dim=len(offsets), device=device, inputs=[keys, size, offsets])
        wp.launch(attribute, dim=(SIDE, SIDE), device=device, inputs=[
            mesh.id, *camera, 2 * diagonal, SIDE, TILE, offsets, entries,
            projected, conics, opacity, centers, normals, sources, materials, evidence])
    if progress:
        progress("Checking visibility", len(probes), len(probes))
    return evidence.numpy(), contact, len(probes)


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


def subdivide(triangles, rows, faces, bary, split):
    """Replace an interior patch by nine smaller splats on the same triangle."""
    from scipy.spatial.transform import Rotation

    ids = np.flatnonzero(split)
    if not len(ids):
        return ids, np.empty(0, dtype=rows.dtype), np.empty((0, 2), np.float64)
    triangles = triangles[faces[ids]].astype(np.float64)
    bary = bary[ids]
    raw = rows[ids].view(np.float32).reshape(len(ids), -1)
    basis = Rotation.from_quat(raw[:, [-3, -2, -1, -4]]).as_matrix()[:, :, :2]
    axes = basis * np.exp(raw[:, None, -7:-5])
    grid = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    edges = triangles[:, :2] - triangles[:, 2:]
    # Convert offsets in the tangent plane to source barycentric coordinates.
    uv = bary[:, None, :] + 0.58 * (grid @ axes.transpose(0, 2, 1) @ np.linalg.pinv(edges))
    weights = np.concatenate([uv, 1 - uv.sum(axis=2, keepdims=True)], axis=2)
    valid = (weights >= 0).all(axis=(1, 2))
    ids = ids[valid]
    xyz = weights[valid] @ triangles[valid]
    children = np.repeat(rows[ids], 9)
    data = children.view(np.float32).reshape(len(children), -1)
    data[:, :3] = xyz.reshape(-1, 3)
    data[:, -7:-5] += np.log(0.39)
    return ids, children, uv[valid].reshape(-1, 2)


@dataclass
class Refinement:
    keep: np.ndarray
    shrink: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    barycentric: np.ndarray
    probes: int

    @property
    def count(self):
        return int(self.keep.sum()) + len(self.children)

    def report(self):
        return dict(input_gaussians=len(self.keep), removed=int((~self.keep).sum()) - len(self.parents),
                    shrunk=int(self.shrink.sum()), subdivided=len(self.parents),
                    probes=self.probes, probe_resolution=SIDE)

    def blocks(self, rows):
        """Yield rows with their original indices, plus new coordinates for split samples."""
        for lo in range(0, len(rows), 131072):
            ids = np.flatnonzero(self.keep[lo:lo + 131072]) + lo
            if not len(ids):
                continue
            block = rows[ids]
            mask = self.shrink[ids]
            for key in ("scale_0", "scale_1"):
                block[key][mask] += np.log(SHRINK)
            yield ids, block, None
        if len(self.parents):
            yield np.repeat(self.parents, 9), self.children, self.barycentric


def refine(triangles, opaque, rows, faces, bary, device, progress=None):
    if (not len(rows) or faces.shape != (len(rows),) or bary.shape != (len(rows), 2)
            or len(opaque) != len(triangles) or faces.min() < 0 or faces.max() >= len(triangles)):
        raise ValueError("Inconsistent source-triangle metadata")
    evidence, contact, probes = measure(triangles, opaque, rows, faces, device, progress)
    if evidence is None:
        remove = shrink = split = np.zeros(len(rows), bool)
    else:
        remove, shrink, split = select(evidence, contact, faces)
    ids, children, uv = subdivide(triangles, rows, faces, bary, split)
    keep = ~remove
    keep[ids] = False
    return Refinement(keep, shrink, ids, children, uv, probes)


def finalize(stage, paths, triangles, groups, masks, count, device, progress, *, deferred=False):
    """Write the CLI model and all per-point arrays in exactly the same order."""
    from contextlib import ExitStack
    from .io import DTYPE, ply_header

    rows, faces, bary, boundary = [
        np.memmap(p, mode="r", dtype=dtype, shape=shape)
        for p, (dtype, shape) in zip(paths, [(DTYPE, (count,)), (np.int32, (count,)),
                                              (np.float64, (count, 2)), (np.bool_, (count,))], strict=True)]
    start = time.perf_counter()
    if deferred:
        # Individual lit objects are relit before the add-on merges their SH3 records.
        # The merged model receives one visibility pass with all nearby objects present.
        plan = None
        info = None
    else:
        opaque = opaque_faces(groups, len(triangles), masks)
        plan = refine(triangles, opaque, rows, faces, bary, device, progress)
        count = plan.count
        info = plan.report()
        info["seconds"] = time.perf_counter() - start
    if not count:
        raise ValueError("Visibility refinement removed every Gaussian")
    if progress:
        progress("Writing Gaussian PLY", len(triangles), len(triangles), count)
    # Sequential writes also work on object-store mounts without writable mmap.
    with ExitStack() as stack:
        target = stack.enter_context((stage / "model.ply").open("wb"))
        target.write(ply_header(count))
        md = stage / "surface_metadata"

        def output(name, src):
            stream = stack.enter_context((md / name).open("wb"))
            np.lib.format.write_array_header_1_0(stream, dict(
                descr=src.dtype.str, fortran_order=False, shape=(count, *src.shape[1:])))
            return stream

        face_out = output("face.npy", faces)
        bary_out = output("barycentric.npy", bary)
        boundary_out = output("boundary.npy", boundary)
        if plan is None:
            blocks = ((slice(lo, lo + 131072), rows[lo:lo + 131072], None)
                      for lo in range(0, count, 131072))
        else:
            blocks = plan.blocks(rows)
        written = 0
        for ids, block, uv in blocks:
            target.write(memoryview(block).cast("B"))
            face_out.write(memoryview(faces[ids]).cast("B"))
            bary_out.write(memoryview(bary[ids] if uv is None else uv).cast("B"))
            boundary_out.write(memoryview(boundary[ids]).cast("B"))
            written += len(block)
        if written != count:
            raise ValueError("Inconsistent visibility output count")
    return count, info
