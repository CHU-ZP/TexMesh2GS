"""Generate a small, redistributable textured mesh fixture without external assets."""
import argparse
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Textured mesh")
    mesh.from_pydata(
        [(0, 0, 0), (2.4, 0, 0), (0.2, 1.4, 0), (2.0, 1.4, 0.2),
         (0.6, 0.4, 0.8), (1.2, 1.0, 0.8)],
        [],
        [(0, 1, 2), (1, 3, 2), (2, 4, 5)],
    )
    mesh.update()
    obj = bpy.data.objects.new("Demo", mesh)
    bpy.context.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name="UVMap")
    coords = [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1),
              (0.1, 0.2), (0.9, 0.2), (0.4, 0.95)]
    for loop, coord in zip(uv.data, coords, strict=True):
        loop.uv = coord

    material = bpy.data.materials.new("Procedural checker")
    material.use_nodes = True
    y, x = np.mgrid[:128, :128]
    checker = ((x // 12 + y // 12) % 2)[..., None]
    texture = np.where(checker == 0, [35, 100, 205], [245, 190, 55]).astype(np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checker.png"
        Image.fromarray(texture).save(path)
        image = bpy.data.images.load(str(path))
        image.pack()
        image.filepath = "//checker.png"
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        material.node_tree.links.new(node.outputs["Color"], material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"])
        mesh.materials.append(material)
        bpy.ops.wm.save_as_mainfile(filepath=str(output))
    sys.stdout.reconfigure(errors="backslashreplace")
    print(output)


if __name__ == "__main__":
    main()
