"""Job-local cache for geometry- and UV-dependent Cycles bakes.

The whitelist deliberately excludes object/world coordinates, random values,
animation, groups, drivers, and attributes read from objects or instances.
"""
from collections import OrderedDict
import hashlib
from pathlib import Path

import bpy
import numpy as np


def array(collection, field, width, dtype):
    data = np.empty(len(collection) * width, dtype=dtype)
    if len(data):
        collection.foreach_get(field, data)
    return data


class BakeCache:
    def __init__(self, limit=192 * 1024**2):
        self.items = OrderedDict()
        self.limit = limit
        self.size = self.hits = self.bakes = 0

    def put(self, key, atlas, path, mask):
        self.bakes += 1
        if key is None:
            return
        uv = array(atlas.data, 'uv', 2, np.float32)
        size = uv.nbytes + path.stat().st_size + (mask.stat().st_size if mask else 0)
        if size > self.limit:
            return
        while self.items and self.size + size > self.limit:
            self.size -= self.items.popitem(last=False)[1][0]
        self.items[key] = (size, uv, path.read_bytes(), mask.read_bytes() if mask else None)
        self.size += size

    def get(self, key):
        if key not in self.items:
            return None
        self.hits += 1
        self.items.move_to_end(key)
        return self.items[key][1:]


def bake_key(obj, size, image_digests):
    """Hash only reproducible shader graphs and their evaluated mesh inputs."""
    mesh = obj.data
    digest = hashlib.sha256()
    attrs = set()
    def add(*values):
        digest.update(repr(values).encode('utf8') + b'\0')

    add(size, len(mesh.vertices), len(mesh.polygons), len(mesh.loops))
    for mat in mesh.materials:
        if mat is None or not mat.use_nodes:
            return None
        tree = mat.node_tree
        if tree.animation_data:
            return None
        add('material', len(tree.nodes))
        for node in tree.nodes:
            if node.type not in {'OUTPUT_MATERIAL', 'BSDF_PRINCIPLED', 'TEX_IMAGE', 'UVMAP',
                                 'MAPPING', 'MIX_RGB', 'MATH', 'ATTRIBUTE', 'RGB', 'VALUE',
                                 'MIX_SHADER', 'BSDF_TRANSPARENT', 'REROUTE'}:
                return None
            if node.mute:
                return None
            add(node.type, node.name)
            for prop in ('blend_type', 'use_alpha', 'use_clamp', 'operation', 'projection',
                         'projection_blend', 'extension', 'interpolation', 'uv_map',
                         'vector_type', 'is_active_output', 'target', 'distribution'):
                if hasattr(node, prop):
                    add(prop, getattr(node, prop))
            if node.type == 'UVMAP' and node.from_instancer:
                return None
            if node.type == 'ATTRIBUTE':
                if node.attribute_type != 'GEOMETRY':
                    return None
                add(node.attribute_name)
                attrs.add(node.attribute_name)
            if node.type == 'TEX_IMAGE':
                image = node.image
                if not image or image.source != 'FILE' or node.projection != 'FLAT':
                    return None
                if image not in image_digests:
                    if image.packed_file:
                        token = hashlib.sha256(image.packed_file.data).digest()
                    else:
                        with Path(bpy.path.abspath(image.filepath)).open('rb') as f:
                            token = hashlib.file_digest(f, 'sha256').digest()
                    image_digests[image] = token
                add(image_digests[image], image.colorspace_settings.name, image.alpha_mode)
            sockets = node.outputs if node.type in {'RGB', 'VALUE'} else node.inputs
            for socket in sockets:
                if socket.is_linked and not socket.is_output:
                    link = socket.links[0]
                    add(socket.identifier, link.from_node.name, link.from_socket.identifier)
                elif hasattr(socket, 'default_value'):
                    val = socket.default_value
                    add(socket.identifier, tuple(val) if hasattr(val, '__len__') and not isinstance(val, str) else val)
    for name in sorted(attrs):
        attr = mesh.attributes.get(name)
        if not attr:
            # Missing named layers evaluate to zero. Built-in shading attributes
            # can depend on the viewing direction, so never cache those.
            if name in {'Generated', 'Normal', 'UV', 'Position', 'Pointiness'} or name.startswith('geom:'):
                return None
            add(name, None)
            continue
        fields = {'FLOAT': ('value', 1, np.float32), 'INT': ('value', 1, np.int32),
                  'FLOAT_COLOR': ('color', 4, np.float32), 'BYTE_COLOR': ('color', 4, np.float32),
                  'FLOAT_VECTOR': ('vector', 3, np.float32), 'FLOAT2': ('vector', 2, np.float32)}
        if attr.data_type not in fields or attr.domain not in ('POINT', 'FACE', 'CORNER'):
            return None
        add(name, attr.data_type, attr.domain)
        digest.update(array(attr.data, *fields[attr.data_type]))
    for layer in mesh.uv_layers:
        add(layer.name, layer.active_render)
        digest.update(array(layer.data, 'uv', 2, np.float32))
    digest.update(array(mesh.vertices, 'co', 3, np.float32))
    digest.update(array(mesh.loops, 'vertex_index', 1, np.int32))
    digest.update(array(mesh.polygons, 'loop_total', 1, np.int32))
    digest.update(array(mesh.polygons, 'material_index', 1, np.int32))
    digest.update(array(mesh.edges, 'use_seam', 1, np.bool_))
    add(tuple(obj.scale))
    return digest.digest()
