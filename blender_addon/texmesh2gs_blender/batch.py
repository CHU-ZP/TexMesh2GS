"""Sequential conversion inside one isolated backend process."""

import json
import os
import shutil
import time
from argparse import Namespace


class PlyStream:
    """Append complete vertex records, then patch the header without a second copy."""

    def __init__(self, stream, lighting):
        from mesh2gaussian.io import ATTRIBUTES
        rest = [f"f_rest_{i}" for i in range(45)] if lighting else []
        self.fields = ATTRIBUTES[:9] + rest + ATTRIBUTES[9:]
        self.properties = b"".join(f"property float {k}\n".encode() for k in self.fields)
        self.stream = stream
        self.count = 0
        self.header()
        self.header_size = self.stream.tell()

    def header(self):
        # Reserve space in a legal PLY comment so even strict vertex-count
        # parsers see exactly one space before an unpadded decimal integer.
        self.stream.seek(0)
        label = f"comment TexMesh2GS{' ' * (20 - len(str(self.count)))}\n"
        self.stream.write(b"ply\nformat binary_little_endian 1.0\n")
        self.stream.write((label + f"element vertex {self.count}\n").encode())
        self.stream.write(self.properties + b"end_header\n")

    def write_rows(self, rows):
        from mesh2gaussian.io import DTYPE
        if rows.dtype != DTYPE or rows.ndim != 1 or len(self.fields) != 17:
            raise ValueError("Invalid SH0 vertex layout.")
        self.stream.write(memoryview(rows).cast("B"))
        self.count += len(rows)

    def append(self, path, count):
        expected = (b"ply\nformat binary_little_endian 1.0\n" +
                    f"element vertex {count}\n".encode() + self.properties + b"end_header\n")
        size = len(expected) + count * len(self.fields) * 4
        with path.open("rb") as source:
            if count <= 0 or path.stat().st_size != size or source.read(len(expected)) != expected:
                raise ValueError("Unexpected Gaussian PLY header, vertex count or file size.")
            shutil.copyfileobj(source, self.stream, length=4 * 1024 * 1024)
        self.count += count


class SceneMapping:
    """Spool geometry and point mappings across snapshots, without keeping Blender objects."""

    def __init__(self, stack, folder):
        from tempfile import TemporaryFile

        self.triangles, self.opaque, self.faces, self.bary = [
            stack.enter_context(TemporaryFile(dir=folder)) for _ in range(4)]
        self.offset = self.total = 0

    def add_mesh(self, triangles, groups, masks):
        import numpy as np
        from mesh2gaussian.visibility import opaque_faces

        self.offset = self.total
        self.total += len(triangles)
        if self.total > np.iinfo(np.int32).max // 3:
            raise ValueError("Too many triangles for visibility queries")
        np.asarray(triangles, np.float64).tofile(self.triangles)
        opaque_faces(groups, len(triangles), masks).tofile(self.opaque)

    def add_samples(self, faces, bary):
        import numpy as np

        (faces.astype(np.int32, copy=False) + self.offset).tofile(self.faces)
        np.asarray(bary, np.float64).tofile(self.bary)

    def finish(self, path, merged, device, progress, record, objects=()):
        """Check the full scene once, including surfaces in different input batches."""
        import numpy as np
        from mesh2gaussian.visibility import refine

        dtype = np.dtype([(key, "<f4") for key in merged.fields])
        if (self.faces.tell() != merged.count * 4 or self.bary.tell() != merged.count * 16
                or path.stat().st_size != merged.header_size + merged.count * dtype.itemsize):
            raise ValueError("Inconsistent merged point mapping")
        rows = np.memmap(path, mode="r", dtype=dtype, offset=merged.header_size)
        plan = refine(np.memmap(self.triangles, mode="r", dtype=np.float64).reshape(-1, 3, 3),
                      np.memmap(self.opaque, mode="r", dtype=np.int32), rows,
                      np.memmap(self.faces, mode="r", dtype=np.int32),
                      np.memmap(self.bary, mode="r", dtype=np.float64).reshape(-1, 2),
                      "cuda:0" if device == "cuda" else "cpu", progress)
        if not plan.count:
            raise ValueError("Visibility refinement removed every Gaussian")
        info = plan.report()
        record(f"Visibility: {plan.probes} views, {info['removed']:,} removed, "
               f"{info['shrunk']:,} shrunk, {info['subdivided']:,} subdivided")
        if info["removed"] or info["shrunk"] or info["subdivided"]:
            progress("Writing refined PLY")
            refined = path.with_suffix(".tmp")
            with refined.open("wb") as stream:
                result = PlyStream(stream, len(merged.fields) > 17)
                for _, block, _ in plan.blocks(rows):
                    stream.write(memoryview(block).cast("B"))
                    result.count += len(block)
                if result.count != plan.count:
                    raise ValueError("Inconsistent refined point count")
                result.header()
            del rows
            refined.replace(path)

        # Report final counts even when a visible surface hides an entire object.
        cursor = 0
        largest = []
        for index, (name, count, elapsed, detail, materials) in enumerate(objects, 1):
            end = cursor + count
            first, last = np.searchsorted(plan.parents, [cursor, end])
            final = int(plan.keep[cursor:end].sum() + 9 * (last - first))
            record(f"{index}/{len(objects)}  {name}  {final:,} Gaussians  "
                   f"{elapsed:.2f}s  Detail {detail:g}")
            if final != count:
                progress("Updating object counts", completed=index, object_points=final)
            if final:
                largest.append((final, name, materials))
            cursor = end
        if objects:
            record("\nLargest objects by Gaussian count (source material slots)")
            for count, name, materials in sorted(largest, reverse=True)[:10]:
                record(f"{count:,}  {name}  {materials}")
            progress("Finalizing scene", completed=len(objects))
        return plan.count


def wait_for_input(folder, parent):
    marker = folder / "ready.json"
    while not marker.exists():
        if not folder.parent.is_dir() or os.getppid() != parent:
            raise RuntimeError("Blender stopped while preparing the next mesh.")
        time.sleep(.02)
    return json.loads(marker.read_text(encoding="utf-8"))


def run(args, convert, progress, record):
    parent = os.getppid()
    objects = []
    args.output.mkdir()
    with (args.output / "model.ply").open("wb") as out:
        merged = PlyStream(out, args.world_lighting)
        index = number = direct = 0
        while index < args.objects:
            folder = args.output.parent / str(number)
            items = wait_for_input(folder, parent)
            if not items or index + len(items) > args.objects:
                raise ValueError("Inconsistent object queue length.")
            part = Namespace(**vars(args))
            part.source = folder / "selection.blend"
            part.output = folder / "result"
            part.sink = None if args.world_lighting else merged
            part.prepared = None
            for item in items:
                name = item["name"]
                part.detail = item["detail"] or args.detail
                part.object_name = name
                part.plain = item.get("plain")
                direct += part.plain is not None
                start = time.monotonic()
                previous = merged.count

                def update(stage, done=0, total=0, points=0, unit="faces"):
                    progress(stage, done, total, previous + points, unit, name=name, completed=index)

                try:
                    if item["skip"]:
                        record(f"Skipped {name}: {item['skip']}", warning=True)
                    else:
                        try:
                            count = convert(part, update)
                        except ValueError as exc:
                            if str(exc) != "No nondegenerate mesh triangles" or merged.count != previous:
                                raise
                            record(f"Skipped {name}: {exc}", warning=True)
                            count = 0
                        if count and part.sink is None:
                            update("Appending to PLY", points=count)
                            merged.append(part.output / "model.ply", count)
                        if merged.count - previous != count:
                            raise ValueError("Unexpected streamed Gaussian count.")
                except Exception as exc:
                    raise RuntimeError(f"{name}: {exc}") from exc
                count = merged.count - previous
                index += 1
                objects.append((name, count, time.monotonic() - start, part.detail,
                                ", ".join(item["materials"]) or "Default material"))
                progress("Object complete" if count else "Object skipped", points=merged.count,
                         name=name, completed=index, object_points=count)
            part.prepared = None
            shutil.rmtree(folder)
            number += 1
        record(f"Input batches: {number}")
        record(f"Direct snapshots: {direct}")
        if not merged.count:
            raise ValueError("No visible mesh faces produced Gaussians.")
        expected = merged.stream.tell()
        merged.header()
        if expected != merged.stream.tell() + merged.count * len(merged.fields) * 4:
            raise ValueError("Unexpected final PLY size.")
    return args.mapping.finish(args.output / "model.ply", merged, args.device,
                               progress, record, objects)
