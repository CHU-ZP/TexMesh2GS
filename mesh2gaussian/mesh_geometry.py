"""World-space Blender triangles, UVs and source textures used by area sampling."""
import json

import numpy as np

def extract_geometry(source, directory, *, object_name=None, vertex_ids=None, raw_scene=None):
    import bpy
    from .blend import extract_scene
    if directory is not None:
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
        directory.mkdir()
    raw, bounds, objects = raw_scene if raw_scene is not None else extract_scene(object_name)
    chunks, uv_chunks, loop_chunks, groups, images = [], [], [], [], []
    offset = skipped = 0
    for index, group in enumerate(raw.values()):
        tri = np.concatenate(group.pop('triangles'))
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        area2 = np.hypot(np.hypot(cross[:, 0], cross[:, 1]), cross[:, 2])
        valid = np.isfinite(tri).all((1, 2)) & np.isfinite(area2) & (area2 > 0)
        skipped += int((~valid).sum())
        tri = tri[valid]
        desc = group['description']
        uv = np.concatenate(group.pop('uvs'))[valid] if group['uvs'] else np.zeros((len(tri), 3, 2), np.float32)
        chunks.append(tri); uv_chunks.append(uv)
        if directory is not None:
            loop_chunks.append(np.concatenate(group.pop('loop_triangles'))[valid])
        if vertex_ids is not None:
            vertex_ids.append(np.concatenate(group.pop('vertex_ids'))[valid])
        groups.append(dict(object=group['object_name'], object_index=group['object_index'],
            material=desc['name'], color=desc['color'], image=None if desc['image'] is None else desc['image'].name,
            has_uv=desc['image'] is not None, alpha=desc['alpha'], alpha_linked=desc['alpha_linked'],
            faces=[offset, offset+len(tri)], charts=[index, index+1]))
        images.append(desc['image'])
        offset += len(tri)
    triangles, uv = np.concatenate(chunks), np.concatenate(uv_chunks)
    if directory is not None:
        np.save(directory/'triangles.npy', triangles)
        np.save(directory/'uv.npy', uv)
        np.save(directory/'loop_triangle.npy', np.concatenate(loop_chunks))
        np.save(directory/'chart.npy', np.repeat(np.arange(len(groups), dtype=np.int32), [len(c) for c in chunks]))
        (directory/'groups.json').write_text(json.dumps(groups, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    return triangles, uv, groups, images, dict(source_bounds=bounds, mesh_objects=len(objects),
        triangles=sum(o['triangles'] for o in objects), retained_triangles=len(triangles),
        skipped_degenerate_faces=skipped, groups=len(groups))
