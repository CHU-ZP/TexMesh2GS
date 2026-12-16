"""Capture evaluated meshes and material inputs without saving the open project."""

import json
from pathlib import Path
import shutil

import bpy
import numpy as np


def fully_transparent(material):
    """Skip only unambiguous zero coverage. Linked alpha still needs sampling."""
    if not material or not material.use_nodes:
        return False
    for output in material.node_tree.nodes:
        if output.type != "OUTPUT_MATERIAL" or not output.is_active_output:
            continue
        links = output.inputs["Surface"].links
        if not links:
            return False
        shader = links[0].from_node
        if shader.type == "BSDF_TRANSPARENT":
            return True
        if shader.type == "BSDF_PRINCIPLED":
            alpha = shader.inputs["Alpha"]
            return not alpha.is_linked and alpha.default_value == 0
    return False


def bounds(objects):
    """World-space bounds without expanding geometry or making mesh copies."""
    low = np.full(3, np.inf)
    high = -low
    for obj in objects:
        matrix = np.asarray(obj.matrix_world)
        corners = np.asarray(obj.bound_box) @ matrix[:3, :3].T + matrix[:3, 3]
        low = np.minimum(low, corners.min(0))
        high = np.maximum(high, corners.max(0))
    return float(np.linalg.norm(high - low))


class Snapshot:
    def __init__(self, directory, world_lighting):
        self.directory = directory
        self.world_lighting = world_lighting
        self.created = []
        self.images = {}
        self.materials = {}
        self.groups = {}

    def image(self, image):
        if image in self.images:
            return self.images[image]
        if image.source not in {"FILE", "GENERATED"} or image.use_multiview:
            raise ValueError(f"{image.name} requires a single file, packed image or generated image.")
        if image.packed_file and not image.is_dirty and not image.library:
            # Blender includes the packed bytes when it writes the temporary library.
            return image

        stem = f"image-{len(self.images)}"
        if image.is_dirty or image.source == "GENERATED":
            width, height = image.size
            if not width or not height:
                raise ValueError(f"{image.name} has no readable pixels.")
            copy = bpy.data.images.new(stem, width, height, alpha=True, float_buffer=image.is_float)
            self.created.append(copy)
            copy.colorspace_settings.name = image.colorspace_settings.name
            pixels = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(pixels)
            copy.pixels.foreach_set(pixels)
            copy.file_format = "OPEN_EXR" if image.is_float else "PNG"
            suffix = ".exr" if image.is_float else ".png"
            path = self.directory / (stem + suffix)
            copy.save(filepath=str(path))
            copy.source = "FILE"
            copy.filepath = str(path)
        else:
            original = Path(bpy.path.abspath(image.filepath, library=image.library))
            path = self.directory / (stem + original.suffix)
            if image.packed_file:
                path.write_bytes(image.packed_file.data)
            elif original.is_file():
                shutil.copyfile(original, path)
            else:
                raise FileNotFoundError(f"Missing image {image.name} at {original}")
            # Loading and decoding large textures belongs to the worker.
            copy = bpy.data.images.new(stem, 1, 1)
            self.created.append(copy)
            copy.source = "FILE"
            copy.filepath = str(path)
            copy.colorspace_settings.name = image.colorspace_settings.name
        copy.alpha_mode = image.alpha_mode
        self.images[image] = copy
        return copy

    def freeze_nodes(self, tree, output, owner):
        # Only expand inputs that can affect material conversion. An unused
        # normal or displacement texture may no longer exist on disk.
        tree.animation_data_clear()
        pending = [output]
        used = set()
        while pending:
            node = pending.pop()
            if node in used:
                continue
            used.add(node)
            if node.type in {"TEX_IMAGE", "TEX_ENVIRONMENT"}:
                if not node.image:
                    raise ValueError(f"Select an image for {node.name}.")
                node.image = self.image(node.image)
            if node.type == "GROUP" and node.node_tree:
                group = node.node_tree
                if group not in self.groups:
                    copy = group.copy()
                    self.created.append(copy)
                    self.groups[group] = copy
                    self.freeze_nodes(copy, active_output(copy, "GROUP_OUTPUT"), owner)
                node.node_tree = self.groups[group]
            for socket in node.inputs:
                if node.type == "OUTPUT_MATERIAL" and socket.name != "Surface":
                    continue
                if node.type == "BSDF_PRINCIPLED":
                    if (self.world_lighting and socket.name in {"Metallic", "Roughness"}
                            and socket.is_linked):
                        raise ValueError(
                            f"{owner} uses a linked {socket.name}. Set a constant "
                            "value or turn off World Lighting."
                        )
                    if socket.name not in {"Base Color", "Alpha", "Transmission Weight", "IOR"}:
                        continue
                pending.extend(link.from_node for link in socket.links)
        for node in list(tree.nodes):
            if node not in used:
                tree.nodes.remove(node)

    def material(self, source):
        if source is None:
            return None
        if source in self.materials:
            return self.materials[source]
        if source.use_nodes:
            material = source.copy()
            self.created.append(material)
            material.animation_data_clear()
            tree = material.node_tree
            self.freeze_nodes(tree, active_output(tree, "OUTPUT_MATERIAL"), source.name)
        else:
            material = bpy.data.materials.new(source.name)
            self.created.append(material)
            material.use_nodes = True
            shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            shader.inputs["Base Color"].default_value = source.diffuse_color
            shader.inputs["Metallic"].default_value = source.metallic
            shader.inputs["Roughness"].default_value = source.roughness
        self.materials[source] = material
        return material

    def add_mesh(self, scene, source, graph):
        evaluated = source.evaluated_get(graph)
        materials = evaluated.material_slots
        if materials and all(fully_transparent(s.material) for s in materials):
            return "fully transparent"
        mesh = bpy.data.meshes.new_from_object(
            evaluated, preserve_all_data_layers=True, depsgraph=graph,
        )
        self.created.append(mesh)
        if not mesh.polygons:
            return "no evaluated faces"
        slots = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        used = set(np.unique(slots))
        for index in range(len(mesh.materials)):
            material = mesh.materials[index]
            if index < len(evaluated.material_slots):
                material = evaluated.material_slots[index].material
            mesh.materials[index] = self.material(material) if index in used else None
        obj = bpy.data.objects.new(source.name, mesh)
        self.created.append(obj)
        obj["texmesh2gs_name"] = source.name
        # Keep local coordinates for procedural baking. Assigning matrix_world
        # to a parentless object alone would discard shear from its parents.
        world = evaluated.matrix_world.copy()
        obj["texmesh2gs_world"] = [value for row in world for value in row]
        obj.matrix_world = world
        scene.collection.objects.link(obj)
        return None


def active_output(tree, node_type):
    for node in tree.nodes:
        if node.type == node_type and node.is_active_output:
            return node
    raise ValueError(f"Missing active output in {tree.name}.")


def input_objects(context, scope):
    if context.mode == "EDIT_MESH":
        objects = [obj for obj in context.objects_in_mode if obj.type == "MESH"]
        for obj in objects:
            obj.update_from_editmode()
    else:
        objects = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if scope == "SCENE":
        objects = [obj for obj in context.view_layer.objects
                   if obj.type == "MESH" and not obj.hide_render and obj.visible_get()]
        if not objects:
            raise ValueError("No visible, render-enabled meshes in this view layer.")
    if not objects:
        raise ValueError("Select at least one mesh in the 3D Viewport.")

    graph = context.evaluated_depsgraph_get()
    selected = set(objects)
    for instance in graph.object_instances:
        if instance.is_instance and instance.parent and instance.parent.original in selected:
            raise ValueError(
                f"{instance.parent.name}: realize instances on the selected mesh before converting."
            )

    return objects


def write_snapshot(context, path, *, world_lighting=False, objects=None, batch=None):
    if objects is None:
        objects = input_objects(context, "SELECTED")
    graph = context.evaluated_depsgraph_get()
    snapshot = Snapshot(path.parent, world_lighting)
    skipped = []
    wm = context.window_manager
    if batch is None:
        wm.progress_begin(0, len(objects) + 1)
    try:
        scene = bpy.data.scenes.new("TexMesh2GS Snapshot")
        snapshot.created.append(scene)
        if world_lighting:
            if not context.scene.world:
                raise ValueError("Add a World background for SH lighting.")
            scene.world = context.scene.world.copy()
            snapshot.created.append(scene.world)
            if scene.world.use_nodes:
                tree = scene.world.node_tree
                snapshot.freeze_nodes(tree, active_output(tree, "OUTPUT_WORLD"), scene.world.name)
        for index, source in enumerate(objects):
            try:
                reason = snapshot.add_mesh(scene, source, graph)
                if batch is not None:
                    batch[index]["skip"] = reason
                if reason:
                    skipped.append(f"{source.name}: {reason}")
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{source.name}: {exc}") from exc
            if batch is None and index % 32 == 0:
                wm.progress_update(index)
        if not scene.objects:
            if batch is not None:
                return
            raise ValueError("No visible mesh faces to convert. " + skipped[0])
        if skipped and batch is None:
            (path.parent / "skipped.json").write_text(json.dumps(skipped), encoding="utf-8")
        if batch is None:
            wm.progress_update(len(objects))
        bpy.data.libraries.write(str(path), {scene}, path_remap="NONE")
        return None
    finally:
        if batch is None:
            wm.progress_end()
        if snapshot.created:
            bpy.data.batch_remove(ids=snapshot.created)


class ObjectQueue:
    """Use at most two snapshots, sharing inputs across nearby small meshes."""

    def __init__(self, context, objects, directory, world_lighting, selected_detail):
        self.directory = directory
        self.world_lighting = world_lighting
        self.scene = context.scene
        self.layer = context.view_layer
        self.frame = context.scene.frame_current_final
        self.items = [(obj.name, obj) for obj in objects]
        self.overrides = {}
        if selected_detail is not None:
            selected = set(context.selected_objects)
            self.overrides = {name: selected_detail for name, obj in self.items if obj in selected}
            if not self.overrides:
                raise ValueError("Select visible meshes for Custom Detail or disable the override.")
        self.index = 0
        self.batch = 0

    def feed(self, context):
        i = self.index
        if i == len(self.items) or (self.batch >= 2 and (self.directory / str(self.batch - 2)).exists()):
            return False
        if (context.scene != self.scene or context.view_layer != self.layer
                or self.scene.frame_current_final != self.frame):
            raise ValueError("The scene, view layer or frame changed. Restart conversion.")
        # The limit is on the temporary input, never on output point count.
        # World lighting reopens the exact prepared project for corner normals.
        batch = []
        objects = []
        graph = context.evaluated_depsgraph_get()
        folder = self.directory / str(self.batch)
        folder.mkdir()
        snapshots = []
        with (folder / "plain.bin").open("wb") as binary:
            self._collect(graph, batch, objects, snapshots, binary)
        if objects:
            write_snapshot(context, folder / "selection.blend", objects=objects,
                           batch=snapshots, world_lighting=self.world_lighting)
        pending = folder / "pending"
        pending.write_text(json.dumps(batch), encoding="utf-8")
        pending.rename(folder / "ready.json")
        self.index += len(batch)
        self.batch += 1
        return True

    def _collect(self, graph, batch, objects, snapshots, binary):
        from .compact import capture
        loops = 0
        i = self.index
        for name, obj in self.items[i:i + (1 if self.world_lighting else 24)]:
            if self.layer.objects.get(name) != obj:
                raise ValueError(f"{name} was removed or renamed. Restart conversion.")
            if obj.mode == "EDIT":
                # The evaluated mesh can be an empty wrapper for an edit BMesh.
                # Flush first, then let new_from_object read the updated graph.
                if batch:
                    break
                obj.update_from_editmode()
                materials = [s.material.name for s in obj.material_slots if s.material]
                item = dict(name=name, detail=self.overrides.get(name), materials=materials, skip=None)
                batch.append(item)
                objects.append(obj)
                snapshots.append(item)
                break
            evaluated = obj.evaluated_get(graph)
            slots = evaluated.material_slots
            mesh = evaluated.data
            reason = None
            if not mesh.polygons:
                reason = "no evaluated faces"
            elif slots and all(fully_transparent(slot.material) for slot in slots):
                reason = "fully transparent"
            size = 0 if reason else len(mesh.loops)
            if batch and loops + size > 262144:
                break
            materials = [s.material.name for s in obj.material_slots if s.material]
            item = dict(name=name, detail=self.overrides.get(name), materials=materials, skip=reason)
            batch.append(item)
            if reason:
                continue
            if not self.world_lighting:
                item["plain"] = capture(evaluated, binary)
            if not item.get("plain"):
                objects.append(obj)
                snapshots.append(item)
            loops += size
            if loops >= 262144:
                break
