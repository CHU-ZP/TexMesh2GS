"""Prepare the private Blender scene in the external Python process."""

import bpy
from mathutils import Euler, Matrix
import numpy as np
from PIL import Image


def upstream(socket):
    while socket.is_linked:
        link = socket.links[0]
        if link.from_node.type != "REROUTE":
            return link.from_socket
        socket = link.from_node.inputs[0]
    return None


def surface(material):
    output = next(n for n in material.node_tree.nodes
                  if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    if not output.inputs["Surface"].is_linked:
        raise ValueError(f"Connect a surface shader to Material Output in {material.name}.")
    return output.inputs["Surface"]


def image_mapping(node):
    """Return the source UV name and an optional affine Point mapping."""
    if (node.type != "TEX_IMAGE" or node.projection != "FLAT"
            or node.extension != "REPEAT" or node.interpolation != "Linear"
            or node.image.colorspace_settings.name != "sRGB" or node.image.is_float):
        return None
    vector = upstream(node.inputs["Vector"])
    transform = None
    if vector is None:
        return "", transform
    if vector.node.type == "MAPPING" and vector.node.vector_type == "POINT":
        inputs = vector.node.inputs
        if any(inputs[name].is_linked for name in ("Scale", "Rotation", "Location")):
            return None
        rotation = Euler(inputs["Rotation"].default_value).to_matrix()
        transform = (np.asarray(rotation)[:2, :2] * np.asarray(inputs["Scale"].default_value)[:2],
                     np.asarray(inputs["Location"].default_value)[:2])
        vector = upstream(inputs["Vector"])
        if vector is None:
            return None
    if vector.node.type == "UVMAP" and not vector.node.from_instancer:
        return vector.node.uv_map, transform
    if vector.node.type == "TEX_COORD" and vector.name == "UV":
        return "", transform
    return None


def direct_material(material):
    """Identify inputs the formal sampler can consume without rasterizing a UV atlas."""
    source = upstream(surface(material))
    if source is None or source.node.type != "BSDF_PRINCIPLED":
        return None
    inputs = source.node.inputs
    color = upstream(inputs["Base Color"])
    alpha = upstream(inputs["Alpha"])
    if inputs["Transmission Weight"].is_linked or inputs["IOR"].is_linked:
        return None
    if not color:
        return (None, None) if alpha is None else None
    mapping = image_mapping(color.node)
    if color.name != "Color" or mapping is None:
        return None
    factor = 1.
    if alpha and alpha.node.type == "MATH" and alpha.node.operation == "MULTIPLY":
        a, b = alpha.node.inputs[:2]
        if b.is_linked:
            a, b = b, a
        if b.is_linked or not a.is_linked:
            return None
        factor = b.default_value
        alpha = upstream(a)
    if alpha and (alpha.node != color.node or alpha.name != "Alpha"):
        return None
    return mapping, factor if alpha else None


def apply_uv(mesh, mappings, name, warn):
    if not mappings:
        return
    render = next((layer for layer in mesh.uv_layers if layer.active_render), None)
    if not render:
        render = mesh.uv_layers.new(name="TexMesh2GS UV", do_init=False)
        if not render:
            raise ValueError(f"{name} needs a free UV layer.")
        # Cycles reads an absent UV attribute as (0, 0). Do not invent an
        # unwrap or change the original data in the user's Blender session.
        render.data.foreach_set("uv", np.zeros(len(mesh.loops) * 2, np.float32))
        warn(f"{name} has no UV map. Using (0, 0) for the Base Color image.")
    mesh.uv_layers.active = render
    if all(mapping == ("", None) for mapping in mappings.values()):
        return
    polygons = np.empty(len(mesh.polygons), np.int32)
    sizes = np.empty_like(polygons)
    mesh.polygons.foreach_get("material_index", polygons)
    mesh.polygons.foreach_get("loop_total", sizes)
    slots = np.repeat(polygons, sizes)
    result = np.empty((len(mesh.loops), 2), np.float32)
    render.data.foreach_get("uv", result.ravel())
    for index, (uv_name, transform) in mappings.items():
        layer = mesh.uv_layers.get(uv_name) if uv_name else render
        uv = np.zeros((len(mesh.loops), 2), np.float32)
        if not layer:
            warn(f"{name} is missing UV map {uv_name}. Using (0, 0).")
        else:
            layer.data.foreach_get("uv", uv.ravel())
        mask = slots == index
        if transform:
            matrix, offset = transform
            result[mask] = uv[mask] @ matrix.T + offset
        else:
            result[mask] = uv[mask]
    render.data.foreach_set("uv", result.ravel())


def transmission_coverage(weight, ior):
    # Normal-incidence Fresnel reflectance approximates the visible glass layer.
    return 1. - weight * (1. - ((ior - 1.) / (ior + 1.)) ** 2)


def connect(tree, socket, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, socket)
    elif socket.type == "RGBA" and np.isscalar(value):
        socket.default_value = (value, value, value, 1.)
    else:
        socket.default_value = value


def value(socket):
    return upstream(socket) or socket.default_value


def mix(tree, factor, first, second):
    if first is None:
        return second
    if second is None:
        return first
    if isinstance(first, float) and isinstance(second, float) and first == second:
        return first
    node = tree.nodes.new("ShaderNodeMixRGB")
    for socket, data in zip(node.inputs, (factor, first, second)):
        connect(tree, socket, data)
    return node.outputs[0]


def channels(tree, shader):
    """Extract color and coverage from a temporary shader graph."""
    if shader is None or shader.node.type == "BSDF_TRANSPARENT":
        return None, 0.
    node = shader.node
    inputs = node.inputs
    if node.type == "MIX_SHADER":
        first = channels(tree, upstream(inputs[1]))
        second = channels(tree, upstream(inputs[2]))
        return tuple(mix(tree, value(inputs[0]), a, b) for a, b in zip(first, second))
    if node.type == "BSDF_PRINCIPLED":
        alpha = value(inputs["Alpha"])
        transmission = value(inputs["Transmission Weight"])
        if isinstance(transmission, bpy.types.NodeSocket) or inputs["IOR"].is_linked:
            raise ValueError("Use scalar Transmission Weight and IOR to approximate glass.")
        if transmission:
            scale = transmission_coverage(transmission, inputs["IOR"].default_value)
            alpha = mix(tree, scale, 0., alpha)
        return value(inputs["Base Color"]), alpha
    if node.type == "BSDF_GLASS":
        if inputs["IOR"].is_linked:
            raise ValueError("Set a constant IOR to approximate glass.")
        return value(inputs["Color"]), transmission_coverage(1., inputs["IOR"].default_value)
    if node.type in {"BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_ANISOTROPIC", "EMISSION"}:
        return value(inputs["Color"]), 1.
    raise ValueError(f"Unsupported surface {node.bl_label}. Use a Principled BSDF or Mix Shader.")


def separate_alpha(tree, changed):
    # During the color-only bake, Cycles can premultiply the RGB channels
    # because the Alpha output no longer feeds the active shader. We apply
    # that alpha separately to Gaussian opacity.
    for node in tree.nodes:
        if node.type == "GROUP" and node.node_tree:
            separate_alpha(node.node_tree, changed)
        if (node.type == "TEX_IMAGE" and node.outputs["Alpha"].is_linked
                and node.image.alpha_mode == "STRAIGHT"):
            changed.add(node.image)
            node.image.alpha_mode = "CHANNEL_PACKED"


def bake_object(obj, directory, index, size, progress, cache, image_digests):
    """Use a separate UV layer so repeated or overlapping input UVs stay valid."""
    from bake_cache import bake_key
    key = bake_key(obj, size, image_digests)
    cached = cache.get(key)
    mesh = obj.data
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    original = next((uv.name for uv in mesh.uv_layers if uv.active_render), None)
    atlas = mesh.uv_layers.new(name="TexMesh2GS Bake", do_init=False)
    if atlas is None:
        raise ValueError(f"{obj.name} needs one free UV layer to bake materials.")
    mesh.uv_layers.active = atlas
    if cached is None:
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(island_margin=4 / size, correct_aspect=False)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        atlas = mesh.uv_layers.active
    else:
        progress(f"Reusing baked material for {obj.name}")
        atlas.data.foreach_set("uv", cached[0])
    if original:
        mesh.uv_layers[original].active_render = True

    targets = []
    changed = set()
    for slot, source in enumerate(list(mesh.materials)):
        material = source.copy() if source else bpy.data.materials.new("Empty Slot")
        if not material.use_nodes:
            material.use_nodes = True
        mesh.materials[slot] = material
        tree = material.node_tree
        if cached is None:
            separate_alpha(tree, changed)
        output = surface(material)
        original_shader = upstream(output)
        try:
            color, alpha = channels(tree, original_shader)
        except ValueError as exc:
            raise ValueError(f"{obj.name}, {material.name}. {exc}") from exc
        if original_shader and original_shader.node.type == "BSDF_PRINCIPLED":
            shader = original_shader.node
        else:
            shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
            if original_shader and original_shader.node.type in {"BSDF_GLOSSY", "BSDF_ANISOTROPIC"}:
                shader.inputs["Metallic"].default_value = 1.
            if original_shader and "Roughness" in original_shader.node.inputs:
                shader.inputs["Roughness"].default_value = original_shader.node.inputs["Roughness"].default_value
        emitter = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(emitter.outputs[0], output)
        target = tree.nodes.new("ShaderNodeTexImage")
        tree.nodes.active = target
        targets.append((tree, shader, emitter.inputs["Color"], target,
                        color if color is not None else 0., alpha))

    def bake(channel):
        image = bpy.data.images.new(f"Atlas {index}", size, size, float_buffer=True)
        for tree, _, socket, target, color, alpha in targets:
            target.image = image
            for link in list(socket.links):
                tree.links.remove(link)
            connect(tree, socket, color if channel == "color" else alpha)
        progress(f"Baking {channel} for {obj.name}")
        result = bpy.ops.object.bake(type="EMIT", uv_layer=atlas.name, margin=3,
                                     margin_type="EXTEND", use_clear=True)
        if result != {"FINISHED"}:
            raise RuntimeError(f"Cycles could not bake {channel} for {obj.name}.")
        pixels = np.empty((size, size, 4), dtype=np.float32)
        image.pixels.foreach_get(pixels.ravel())
        bpy.data.images.remove(image)
        return pixels[::-1, :, :3]

    from mesh2gaussian.color import linear_to_srgb

    path = directory / f"bake-{index}.png"
    alpha_path = directory / f"alpha-{index}.npy"
    opacity = None
    if cached is None:
        rgb = linear_to_srgb(bake("color").clip(0, 1))
        Image.fromarray(np.rint(255 * rgb).astype(np.uint8)).save(path, compress_level=1)
        if any(isinstance(t[-1], bpy.types.NodeSocket) or t[-1] != 1. for t in targets):
            opacity = alpha_path
            np.save(opacity, bake("opacity")[:, :, 0].clip(0, 1))
        for image in changed:
            image.alpha_mode = "STRAIGHT"
        cache.put(key, atlas, path, opacity)
    else:
        path.write_bytes(cached[1])
        if cached[2] is not None:
            opacity = alpha_path
            opacity.write_bytes(cached[2])
    atlas.active_render = True
    texture = bpy.data.images.load(str(path))
    for material, (tree, shader, _, node, _, _) in zip(mesh.materials, targets, strict=True):
        node.image = texture
        tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        tree.links.new(shader.outputs[0], surface(material))
    return opacity


def world_light(directory):
    from mesh2gaussian.color import srgb_to_linear
    from mesh2gaussian.pbr_transfer import project_environment, save_light

    world = bpy.context.scene.world
    output = directory / "light.json"
    if not world.node_tree:
        color = world.color
        strength = 1.
        source = None
    else:
        node = next(n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD" and n.is_active_output)
        background = upstream(node.inputs["Surface"])
        if not background or background.node.type != "BACKGROUND":
            raise ValueError("Connect a Background shader directly to World Output.")
        inputs = background.node.inputs
        if inputs["Strength"].is_linked:
            raise ValueError("Set a constant strength for World lighting.")
        strength = inputs["Strength"].default_value
        color = inputs["Color"].default_value[:3]
        source = upstream(inputs["Color"])
    if source:
        node = source.node
        if (node.type != "TEX_ENVIRONMENT" or node.projection != "EQUIRECTANGULAR"
                or node.inputs["Vector"].is_linked):
            raise ValueError("Use an equirectangular Environment Texture with an unconnected Vector.")
        image = node.image
        w, h = image.size
        if not w or not h:
            raise ValueError(f"Cannot read environment {image.name}.")
        pixels = np.empty((h, w, 4), np.float32)
        image.pixels.foreach_get(pixels.ravel())
        # Blender maps azimuth zero to u=0.5 and increases u clockwise.
        environment = np.roll(pixels[::-1, ::-1, :3], w // 2, axis=1)
        if not image.is_float and image.colorspace_settings.name == "sRGB":
            environment = srgb_to_linear(environment)
        light = project_environment(environment.clip(0) * strength)
    else:
        light = np.zeros((16, 3))
        light[0] = np.asarray(color) * strength * np.sqrt(4. * np.pi)
    save_light(output, light, 3)
    return output


def prepare(source, size, progress, warn, cache, *, save):
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    materials = dict.fromkeys(m for obj in objects for m in obj.data.materials if m)
    direct = {m: direct_material(m) for m in materials}
    masks = {}
    names = {}
    image_digests = {}
    for index, obj in enumerate(objects):
        mesh = obj.data
        name = obj.get("texmesh2gs_name", obj.name)
        names[name] = obj.name
        if any(mat and direct[mat] is None for mat in mesh.materials):
            def bake_progress(stage):
                progress(stage.replace(obj.name, name), index, len(objects), unit="meshes")
            try:
                mask = bake_object(obj, source.parent, index, size, bake_progress, cache, image_digests)
            except Exception as exc:
                raise RuntimeError(f"{name}: {exc}") from exc
            if mask:
                for mat in mesh.materials:
                    masks[mat.name] = (1., mask)
        else:
            apply_uv(mesh, {i: direct[m][0] for i, m in enumerate(mesh.materials)
                            if m and direct[m][0]}, name, warn)
        world = Matrix(np.asarray(obj["texmesh2gs_world"]).reshape(4, 4))
        mesh.transform(world)
        obj.matrix_world = Matrix.Identity(4)

    for mat, spec in direct.items():
        if spec is None or not mat.users:
            continue
        tree = mat.node_tree
        shader = upstream(surface(mat))
        tree.links.new(shader, surface(mat))
        inputs = shader.node.inputs
        scale = transmission_coverage(inputs["Transmission Weight"].default_value,
                                      inputs["IOR"].default_value)
        mask = None
        if spec[0]:
            node = upstream(inputs["Base Color"]).node
            tree.links.new(node.outputs["Color"], inputs["Base Color"])
            for link in list(node.inputs["Vector"].links):
                tree.links.remove(link)
            if spec[1] is not None:
                scale *= spec[1]
                image = node.image
                if image.alpha_mode != "NONE":
                    width, height = image.size
                    if not width or not height:
                        raise ValueError(f"Cannot read the alpha channel of {image.name}.")
                    pixels = np.empty((height, width, 4), dtype=np.float32)
                    image.pixels.foreach_get(pixels.ravel())
                    alpha = pixels[::-1, :, 3]
                    if not np.all(alpha == 1):
                        mask = source.parent / f"alpha-{len(masks)}-image.npy"
                        np.save(mask, alpha)
        if spec[1] is None:
            scale *= inputs["Alpha"].default_value
        if scale != 1. or mask:
            masks[mat.name] = (scale, mask)
    if not save:
        return source, masks, names
    normalized = source.with_name("prepared.blend")
    bpy.data.libraries.write(str(normalized), {bpy.context.scene})
    return normalized, masks, names
