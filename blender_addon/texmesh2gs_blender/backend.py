"""Run the installed TexMesh2GS package outside the interactive Blender process."""

import argparse
from contextlib import ExitStack
import importlib
import inspect
import json
import os
import traceback
from pathlib import Path
import sys
import time


def progress(stage, done=0, total=0, points=0, unit="faces", **extra):
    if stage in ("Finding nearby meshes", "Placing mesh probes"):
        unit = "meshes"
    elif stage == "Checking visibility":
        unit = "views"
    print("TexMesh2GS " + json.dumps(dict(stage=stage, done=done, total=total, points=points,
                                         unit=unit, **extra)),
          flush=True)


def progress_options(function, callback):
    # Backends installed before the optional callback was added still log stages.
    return {"progress": callback} if "progress" in inspect.signature(function).parameters else {}


def point_progress(stage, progress):
    next_update = 0.

    def update(done, total):
        nonlocal next_update
        if time.monotonic() >= next_update or done == total:
            progress(stage, done, total, unit="points")
            next_update = time.monotonic() + .25

    return update


def relight(output, light, device, progress):
    from mesh2gaussian.pbr_bundle import attach, relight as render_sh
    from mesh2gaussian.pbr_transfer import build_table

    directory = output.parent
    table = directory / "transfer.npz"
    bundle = directory / "pbr"
    progress("Preparing world lighting")
    build_table().save(table)
    stage = "Reading metallic, roughness and surface normals"
    progress(stage)
    attach(output, bundle, table, **progress_options(attach, point_progress(stage, progress)))
    stage = "Computing view-dependent SH colors"
    progress(stage)
    model = directory / "lit.ply"
    info = render_sh(bundle, light, model, device=device,
                     **progress_options(render_sh, point_progress(stage, progress)))
    model.replace(output / "model.ply")
    return info


def convert(args, initialize, progress, warn):
    from materials import prepare, world_light

    from mesh2gaussian.surface import SurfaceOptions
    from mesh2gaussian.local_observation import MipCache
    from mesh2gaussian.texture_pyramid import TextureCache
    from mesh2gaussian.blend import load_texture

    if args.objects and args.plain:
        from compact import read
        source = args.source.with_name('plain.bin')
        alpha = args.plain['alpha']
        masks = {args.object_name: (alpha, None)} if alpha != 1. else {}
        sampling = SurfaceOptions(masks, sink=args.sink, adaptive=not args.classic,
                                  raw=read(source, args.object_name, args.plain))
        light = None
    else:
        if args.prepared is None:
            progress("Preparing materials")
            source, masks, names = prepare(args.source, args.bake_size, progress, warn, args.cache,
                                           save=args.world_lighting)
            # The mip cache keys use Blender pointers, valid for one snapshot only.
            textures = (TextureCache(load_texture, native=True, cuda_pyramid=args.device == 'cuda'),
                        MipCache(args.device))
            args.prepared = source, masks, names, textures
        source, masks, names, textures = args.prepared
        light = world_light(args.source.parent) if args.world_lighting else None
        sampling = SurfaceOptions(masks, sink=args.sink, adaptive=not args.classic,
                                  object_name=names[args.object_name] if args.objects else None,
                                  textures=textures)
    sampling.scene = args.mapping
    options = dict(device=args.device, detail=args.detail, progress=progress,
                   preserve_objects=args.objects != 1, scene_extent=args.scene_extent,
                   surface=sampling)
    progress(f"Preparing the {args.device.upper()} backend")
    try:
        report = initialize(source, args.output, **options)
    except ValueError as exc:
        if str(exc) == "cannot mmap an empty file":
            raise ValueError("No Gaussians sampled. Increase Detail and retry.") from exc
        raise
    if light:
        lighting = relight(args.output, light, args.device, progress)
        report["model_sha256"] = lighting["output_sha256"]
        report["lighting"] = lighting
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report["gaussians"]


def run_conversion(args, initialize):
    # Python -I excludes the script directory. Use the installed add-on helpers.
    if str(Path(__file__).parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).parent))
    warnings = 0
    from batch import SceneMapping
    with ExitStack() as stack:
        log = stack.enter_context((args.output.parent / "objects.txt").open("w", encoding="utf-8"))
        # Joint world lighting already runs the regular initialization before relighting.
        args.mapping = (SceneMapping(stack, args.output.parent)
                        if args.objects or not args.world_lighting else None)

        def record(text, warning=False):
            nonlocal warnings
            if warning:
                warnings += 1
                text = "Warning: " + text
            print(text, file=log, flush=True)

        def run_part(part, update):
            return convert(part, initialize, update, lambda text: record(text, warning=True))

        from bake_cache import BakeCache
        args.cache = BakeCache()
        args.prepared = None
        args.sink = None
        if args.objects:
            import batch
            count = batch.run(args, run_part, progress, record)
        else:
            skipped = args.source.parent / "skipped.json"
            if skipped.exists():
                for reason in json.loads(skipped.read_text(encoding="utf-8")):
                    record(f"Skipped {reason}", warning=True)
            if args.world_lighting:
                count = run_part(args, progress)
            else:
                from batch import PlyStream
                args.output.mkdir()
                with (args.output / "model.ply").open("wb") as stream:
                    args.sink = PlyStream(stream, False)
                    count = run_part(args, progress)
                    if count != args.sink.count:
                        raise ValueError("Inconsistent streamed point count")
                    args.sink.header()
                count = args.mapping.finish(args.output / "model.ply", args.sink, args.device,
                                            progress, record)
        record(f"Cycles bakes: {args.cache.bakes}, reused: {args.cache.hits}")
        record(f"Total: {count:,} Gaussians, {warnings} warnings")
    progress("Complete", points=count, warnings=warnings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--objects", type=int)
    parser.add_argument("--scene-extent", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--detail", type=float, default=1.0)
    parser.add_argument("--bake-size", type=int, default=1024)
    parser.add_argument("--classic", action="store_true")
    parser.add_argument("--world-lighting", action="store_true")
    args = parser.parse_args(argv)
    try:
        from mesh2gaussian import __version__, initialize_local_observation
        importlib.import_module("mesh2gaussian.local_observation")
        importlib.import_module("mesh2gaussian.visibility")
        if args.device == "cuda" and args.world_lighting:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("World lighting on CUDA requires a CUDA build of PyTorch.")
    except ImportError as exc:
        raise RuntimeError(f"Install mesh2gs 1.7 or newer and its dependencies in Backend Python. {exc}") from exc

    if "surface" not in inspect.signature(initialize_local_observation).parameters:
        raise RuntimeError("Install the matching mesh2gs backend for TexMesh2GS 1.4 or newer.")
    if args.source or args.objects:
        run_conversion(args, initialize_local_observation)
    else:
        from mesh2gaussian.texture_partition_v1 import prepare_cuda, resolve_backend
        from mesh2gaussian.texture_native import library

        backend = resolve_backend(args.device)
        if backend.device == "cuda":
            prepare_cuda(backend)
        else:
            from mesh2gaussian.local_cpu import prepare_cpu

            prepare_cpu()
        library()
        import warp
        warp.get_device("cuda:0" if backend.device == "cuda" else "cpu")
        message = f"TexMesh2GS {__version__} is ready on {backend.device.upper()}."
        print(message)


def serve():
    """Consume jobs from the launching Blender's private stdin pipe."""
    import gc
    script_dir = str(Path(__file__).resolve().parent)
    sys.path.insert(0, script_dir)
    for line in sys.stdin.buffer:
        folder, argv = json.loads(line)
        folder = Path(folder)
        code = 1
        # Native libraries also write to these descriptors. Close the log
        # before publishing completion so the client can remove it on Windows.
        with (folder / "backend.log").open("ab") as log, open(os.devnull, "wb") as null:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                main(argv)
                code = 0
            except Exception:
                traceback.print_exc()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(null.fileno(), 1)
                os.dup2(null.fileno(), 2)
        if not code and "bpy" in sys.modules:
            # Release the last scene, images and masks between independent jobs.
            import bpy
            bpy.ops.wm.read_factory_settings(use_empty=True)
            gc.collect()
        pending = folder / "finished.tmp"
        pending.write_text(str(code), encoding="ascii")
        pending.replace(folder / "finished")
        if code:
            return


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        serve()
    else:
        main()
