"""Coverage-aware sampling for evaluated Blender meshes.

An output sink receives validated, ordered SH0 records directly. SH3 and the
standalone converter retain the full metadata path used by pbr_bundle.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .color import linear_to_srgb
from .io import SH_C0
from .texture_pyramid import linear_lookup

BLOCK = 262144
TEXTURED_RADIUS = 10.
INTERIOR_RADIUS = 24.
EDGE_RADIUS = 8.


@dataclass
class SurfaceOptions:
    masks: dict
    sink: object = None
    object_name: str | None = None
    adaptive: bool = True
    textures: object = None
    raw: tuple | None = None
    scene: object = None


def limit_distance(field, geometry, area, extent, width, fov):
    """Avoid treating a sparse mesh as a solid box, or every prop as a close-up."""
    if extent is not None:
        lo, hi = geometry['source_bounds']
        diagonal = float(np.linalg.norm(np.subtract(hi, lo)))
        lower, upper = min(extent / 3, 8 * diagonal), max(extent / 3, diagonal)
    elif geometry['mesh_objects'] == 1:
        lower, upper = 0., math.sqrt(area) * width / (128 * math.tan(math.radians(fov) / 2))
    else:
        return None
    for key in ('anchor_distance', 'face_distance'):
        np.clip(field[key], lower, upper, out=field[key])
    return [lower, upper]


def edge_splits(vertices, masks, roots, centers, cov, radius, sigma):
    """Only refine subregions near open boundaries and creases on plain surfaces."""
    result = radius > INTERIOR_RADIUS
    test = np.flatnonzero((radius > EDGE_RADIUS) & ~result & (masks[roots] != 0))
    if len(test):
        keys = roots[test]
        v = vertices[keys]
        e = np.roll(v, -1, axis=1) - v
        normal = e[:, :, ::-1].copy()
        normal[:, :, 0] *= -1.
        # Both sides scale quadratically with edge length.
        dist = np.einsum('nki,nki->nk', centers[test, None] - v, normal)
        var = np.einsum('nki,nij,nkj->nk', normal, cov[test], normal)
        active = (masks[keys, None] & np.array([1, 2, 4])) != 0
        result[test] = (active & (dist**2 < (1.6 * sigma)**2 * var)).any(1)
    return result


@lru_cache(maxsize=1)
def _depth_table():
    from scipy.special import spence
    return spence(1. - np.linspace(0., .99, 4097))


def _mask(path):
    return np.load(path, mmap_mode='r')[:, :, None] if path else None


def _check(cache, code):
    if code < 0:
        raise RuntimeError(cache.device.upper() + ' surface sampling: ' +
                           cache.lib.m2g_pack_error().decode())


class Surface:
    """Per-object state. The worker never shares Blender pointers across files."""

    def __init__(self, options, cache, rho, uv, groups):
        self.cache = cache
        self.options = options
        self.rho = np.ascontiguousarray(rho, np.float64)
        self.uv = np.ascontiguousarray(uv, np.float32)
        self.groups = groups
        if options.scene is not None:
            options.scene.add_mesh(cache.triangles, groups, options.masks)
        self.edges = np.full(len(rho), 7, np.uint8)
        self.pooled = np.zeros(len(rho), bool)
        self.patches = {}
        self.ends = np.array([g['faces'][1] for g in groups], np.int32)
        lib = cache.lib
        v, i = ct.c_void_p, ct.c_int
        lib.m2g_surface_groups.argtypes = [v, i, i] + [v] * 9
        lib.m2g_surface_groups.restype = i
        lib.m2g_surface_opacity.argtypes = [v, i, v, v, v, v]
        lib.m2g_surface_opacity.restype = i

    def aggregate(self, vertices, stats, progress=None):
        """Keep smooth connected subpixel patches within one material and UV chart."""
        keep = np.ones(len(self.rho), bool)
        frames = self.cache.frames
        tri = np.ascontiguousarray(self.cache.triangles, np.float64)
        vertices = np.ascontiguousarray(vertices, np.int32)
        if (vertices.shape != (len(keep), 3) or tri.shape != (len(keep), 3, 3)
                or self.uv.shape != (len(keep), 3, 2)):
            raise ValueError('Inconsistent triangle, vertex or UV counts')
        for index, group in enumerate(self.groups):
            first, last = group['faces']
            for start in range(first, last, BLOCK):
                stop = min(last, start + BLOCK)
                n = stop - start
                if n < 2:
                    continue
                if progress and (start > first or index % 128 == 0):
                    progress("Grouping surface triangles", start, len(keep))
                rep = np.empty(n, np.int32)
                ids = np.empty(n, np.int32)
                offsets = np.empty(n + 1, np.int32)
                sl = slice(start, stop)
                original = frames['area'][sl].copy()
                count = self.cache.lib.m2g_surface_groups(
                    self.cache.handle, start, n, self.rho[sl].ctypes.data,
                    frames[sl].ctypes.data, tri[sl].ctypes.data, vertices[sl].ctypes.data,
                    self.uv[sl].ctypes.data if group['has_uv'] else None,
                    self.edges[sl].ctypes.data, rep.ctypes.data, ids.ctypes.data, offsets.ctypes.data)
                _check(self.cache, count)
                if not count:
                    continue
                ids = ids[:offsets[count]]
                reps = rep[:count] + start
                keep[ids + start] = False
                keep[reps] = True
                self.pooled[reps] = True
                if group['has_uv']:
                    self.patches.setdefault(index, []).append(
                        (reps, ids + start, offsets[:count].copy(), original[ids]))
        stats['pooled_faces'] = int(len(keep) - keep.sum())
        return keep

    def patch_colors(self, index, image):
        """Average premultiplied linear color across each patch before SH encoding."""
        patches = self.patches.pop(index, ())
        if not patches:
            return
        group = self.groups[index]
        _, path = self.options.masks.get(group['material'], (1., None))
        mask = _mask(path)
        averaged = []
        for reps, ids, starts, areas in patches:
            center = self.uv[ids].mean(axis=1, dtype=np.float64)
            rgb = linear_lookup(image, center)
            opacity = None
            if mask is not None:
                areas *= linear_lookup(mask, center)[:, 0]
                opacity = np.add.reduceat(areas, starts) / self.cache.frames['area'][reps]
            weights = np.add.reduceat(areas, starts)
            color = np.add.reduceat(rgb * areas[:, None], starts, axis=0)
            color /= np.maximum(weights[:, None], 1.e-300)
            averaged.append((reps, color, opacity))
        reps = np.concatenate([a[0] for a in averaged])
        order = np.argsort(reps)
        color = np.concatenate([a[1] for a in averaged])[order]
        opacity = np.concatenate([a[2] for a in averaged])[order] if mask is not None else None
        self.patches[index] = (reps[order], color, opacity)

    def _material(self, index, rows, faces, bary, alpha):
        group = self.groups[index]
        factor, path = self.options.masks.get(group['material'], (1., None))
        if path:
            uv = self.uv[faces]
            coords = uv[:, 2] + np.einsum('ni,nij->nj', bary,
                                         uv[:, :2].astype(np.float64) - uv[:, 2:3])
            alpha[:] = linear_lookup(_mask(path), coords)[:, 0]
        if index in self.patches:
            reps, rgb, coverage = self.patches[index]
            a, b = np.searchsorted(reps, [faces[0], int(faces[-1]) + 1])
            if a < b:
                where = np.searchsorted(faces, reps[a:b])
                # A pooled patch is already smaller than the split threshold.
                for channel, color in enumerate(linear_to_srgb(rgb[a:b].clip(0, 1)).T):
                    rows[f'f_dc_{channel}'][where] = (color - .5) / SH_C0
                if coverage is not None:
                    alpha[where] = coverage[a:b]
            if b == len(reps):
                self.patches.pop(index)
        alpha *= factor

    def finish(self, rows, faces, bary, areas):
        """Apply coverage to a bounded pack batch before any data is written."""
        alpha = None
        if self.options.masks or self.patches:
            alpha = np.ones(len(rows), np.float64)
            start = 0
            while start < len(faces):
                index = int(self.ends.searchsorted(faces[start], side='right'))
                end = int(np.searchsorted(faces, self.ends[index]))
                sl = slice(start, end)
                self._material(index, rows[sl], faces[sl], bary[sl], alpha[sl])
                start = end
        if self.options.adaptive:
            density = self.rho[faces]
            areas = np.ascontiguousarray(areas, np.float64)
            code = self.cache.lib.m2g_surface_opacity(
                rows.ctypes.data, len(rows), density.ctypes.data, areas.ctypes.data,
                alpha.ctypes.data if alpha is not None else None,
                _depth_table().ctypes.data if alpha is not None else None)
            _check(self.cache, code)
        elif alpha is not None:
            opacity = np.clip(.99 * alpha, 1.e-6, .99)
            rows['opacity'] = np.log(opacity / (1. - opacity))
        if not np.isfinite(rows.view(np.float32)).all():
            raise ValueError('Nonfinite surface sample')
        if self.options.scene is not None:
            self.options.scene.add_samples(faces, bary)
