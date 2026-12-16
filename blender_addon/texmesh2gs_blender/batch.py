"""Sequential conversion inside one isolated backend process."""

import json
import os
import shutil
import time
from argparse import Namespace
from heapq import heappush, heappushpop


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


def wait_for_input(folder, parent):
    marker = folder / "ready.json"
    while not marker.exists():
        if not folder.parent.is_dir() or os.getppid() != parent:
            raise RuntimeError("Blender stopped while preparing the next mesh.")
        time.sleep(.02)
    return json.loads(marker.read_text(encoding="utf-8"))


def run(args, convert, progress, record):
    parent = os.getppid()
    largest = []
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
                record(f"{index}/{args.objects}  {name}  {count:,} Gaussians  "
                       f"{time.monotonic() - start:.2f}s  Detail {part.detail:g}")
                if count:
                    entry = (count, name, ", ".join(item["materials"]) or "Default material")
                    push = heappush if len(largest) < 10 else heappushpop
                    push(largest, entry)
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
    record("\nLargest objects by Gaussian count (source material slots)")
    for count, name, materials in sorted(largest, reverse=True):
        record(f"{count:,}  {name}  {materials}")
    return merged.count
