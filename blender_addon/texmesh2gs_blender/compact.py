"""Binary snapshots for small constant-color meshes without a shader bake."""
import numpy as np


def constant(material):
    if not material:
        return dict(color=[.5]*3, alpha=1.)
    if not material.use_nodes:
        color, alpha = material.diffuse_color, 1.
    else:
        output = next((n for n in material.node_tree.nodes
                       if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if not output or not output.inputs["Surface"].is_linked:
            return None
        shader = output.inputs["Surface"].links[0].from_node
        if shader.type != "BSDF_PRINCIPLED" or shader.mute:
            return None
        inputs = shader.inputs
        if any(inputs[k].is_linked for k in ("Base Color", "Alpha", "Transmission Weight", "IOR")):
            return None
        color = inputs["Base Color"].default_value
        transmission = inputs["Transmission Weight"].default_value
        ior = inputs["IOR"].default_value
        alpha = inputs["Alpha"].default_value * (1. - transmission * (1. - ((ior-1)/(ior+1))**2))
    linear = np.clip(color[:3], 0., 1.)
    rgb = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
    return dict(color=rgb.tolist(), alpha=alpha)


def capture(obj, stream):
    """The evaluated mesh stays read-only. General polygons use Blender's exporter."""
    mesh = obj.data
    if (len(mesh.loops) != 3 * len(mesh.polygons) or len(mesh.loops) > 262144
            or len(mesh.vertices) > 262144 or len(obj.material_slots) > 1):
        return None
    spec = constant(obj.material_slots[0].material if obj.material_slots else None)
    if spec is None:
        return None
    v = np.empty((len(mesh.vertices), 3), np.float32)
    ids = np.empty((len(mesh.polygons), 3), np.int32)
    mesh.vertices.foreach_get('co', v.ravel())
    mesh.loops.foreach_get('vertex_index', ids.ravel())
    matrix = np.asarray(obj.matrix_world, np.float32)
    v = v @ matrix[:3, :3].T + matrix[:3, 3]
    spec.update(offset=stream.tell(), vertices=len(v), triangles=len(ids))
    stream.write(memoryview(v).cast('B'))
    stream.write(memoryview(ids).cast('B'))
    return spec


def read(path, name, spec):
    """Construct one source group in the same format as blend.extract_scene."""
    with path.open('rb') as stream:
        stream.seek(spec["offset"])
        v = np.fromfile(stream, np.float32, 3 * spec['vertices']).reshape(-1, 3)
        ids = np.fromfile(stream, np.int32, 3 * spec['triangles']).reshape(-1, 3)
    if (len(v) != spec['vertices'] or len(ids) != spec['triangles']
            or ids.min() < 0 or ids.max() >= len(v)):
        raise ValueError("Invalid mesh snapshot")
    desc = dict(name=name, color=spec['color'], image=None, alpha=spec['alpha'], alpha_linked=False)
    group = dict(description=desc, object_name=name, object_index=0, vertex_ids=[ids],
                 triangles=[v.astype(np.float64)[ids]], uvs=[])
    bounds = [v.min(axis=0).tolist(), v.max(axis=0).tolist()]
    return {0: group}, bounds, [dict(triangles=len(ids))]
