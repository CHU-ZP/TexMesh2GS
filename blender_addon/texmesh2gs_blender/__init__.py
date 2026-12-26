bl_info = {
    "name": "TexMesh2GS",
    "description": "Convert selected meshes or a visible scene to a Gaussian PLY",
    "author": "TexMesh2GS contributors",
    "version": (1, 4, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > TexMesh2GS",
    "category": "Import-Export",
}

import atexit
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import textwrap
import time

import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
    PointerProperty, StringProperty,
)

from .snapshot import bounds, input_objects, ObjectQueue, write_snapshot


class TexMesh2GSPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    python_executable: StringProperty(
        name="Backend Python",
        description="Absolute path to the Python 3.13 executable with mesh2gs installed",
        subtype="FILE_PATH",
    )
    cuda_toolkit: StringProperty(
        name="CUDA Toolkit",
        description="CUDA Toolkit directory containing bin/nvcc. Leave empty to use the environment",
        subtype="DIR_PATH",
    )

    keep_alive: BoolProperty(
        name="Reuse Backend", default=True,
        description="Keep Python and the device initialized for up to 90 seconds between conversions",
    )

    def draw(self, context):
        self.layout.prop(self, "python_executable")
        self.layout.prop(self, "cuda_toolkit")
        self.layout.prop(self, "keep_alive")


class TexMesh2GSResult(bpy.types.PropertyGroup):
    result: StringProperty(default="Queued")


class TEXMESH2GS_UL_objects(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.split(factor=.58)
        row.label(text=item.name)
        if _job and _job.queue and index == _job.completed:
            if _job.total and _job.object_name == item.name:
                row.progress(factor=_job.done / _job.total, type="BAR")
            else:
                row.label(text="Running", icon="TIME")
        else:
            row.label(text=item.result)


class TexMesh2GSSettings(bpy.types.PropertyGroup):
    objects: CollectionProperty(type=TexMesh2GSResult, options={"SKIP_SAVE"})
    object_index: IntProperty(options={"SKIP_SAVE"})
    show_objects: BoolProperty(name="Object Progress", default=True, options={"SKIP_SAVE"})
    scope: EnumProperty(
        name="Scope",
        items=[("SELECTED", "Selected", "Selected meshes or meshes being edited"),
               ("SCENE", "Visible Scene", "Visible, render-enabled meshes in the current view layer")],
        default="SELECTED",
    )
    adaptive: BoolProperty(
        name="Adaptive Sampling", default=True,
        description="Pool connected tiny triangles and refine edges. Disable for 1.2 sampling",
    )
    per_object: BoolProperty(
        name="One by One", default=True,
        description="Sample each mesh independently and stream the results into one PLY. "
                    "Disable to estimate viewing distances from all meshes together",
    )
    scene_scale: BoolProperty(
        name="Refine Large Surfaces", default=True,
        description="Use the overall bounds to add detail to broad surfaces in a multi-object "
                    "conversion. This can increase file size",
    )
    output: StringProperty(
        name="Output PLY", subtype="FILE_PATH", default=str(Path.home() / "gaussians.ply"),
        description="Path for the Gaussian PLY. Choose a new file in an existing directory",
    )
    device: EnumProperty(
        name="Device",
        items=[("cpu", "CPU", "Convert on the CPU"), ("cuda", "CUDA", "Convert on an NVIDIA GPU")],
        default="cpu",
    )
    detail: FloatProperty(
        name="Detail", default=1.0, min=0.001, soft_min=0.25, soft_max=4.0, precision=3,
        description="Relative detail. A value of 2 halves the estimated viewing distance",
    )
    override_detail: BoolProperty(
        name="Custom Detail for Selection", default=False,
        description="Use a separate Detail for selected meshes when converting the visible scene",
    )
    selected_detail: FloatProperty(
        name="Selected Detail", default=2.0, min=0.001, soft_min=0.25, soft_max=4.0, precision=3,
        description="Absolute Detail for the meshes selected when the conversion starts",
    )
    bake_size: EnumProperty(
        name="Bake Size",
        items=[(str(n), str(n), f"{n} × {n} pixels per mesh") for n in (256, 512, 1024, 2048, 4096)],
        default="1024",
        description="Resolution used when Cycles needs to bake a complex material",
    )
    world_lighting: BoolProperty(
        name="World Lighting (SH3)",
        description="Use the World background, scalar metallic and roughness to compute "
                    "view-dependent color. CUDA lighting requires PyTorch",
    )


def _absolute_path(value):
    if value.startswith("//") and not bpy.data.filepath:
        raise ValueError("Use an absolute path when the Blender project is unsaved.")
    path = Path(bpy.path.abspath(value)).expanduser()
    if not path.is_absolute():
        raise ValueError("Choose an absolute path.")
    return path


def _backend(context, device):
    preferences = context.preferences.addons[__package__].preferences
    if not preferences.python_executable.strip():
        raise ValueError("Set Backend Python in Edit > Preferences > Add-ons > TexMesh2GS.")
    python = _absolute_path(preferences.python_executable)
    if not python.is_file():
        raise FileNotFoundError(f"Backend Python executable not found at {python}")
    env = os.environ.copy()
    if device == "cuda":
        compiler = "nvcc.exe" if os.name == "nt" else "nvcc"
        if preferences.cuda_toolkit:
            bin_dir = _absolute_path(preferences.cuda_toolkit) / "bin"
            if not (bin_dir / compiler).is_file():
                raise FileNotFoundError(f"CUDA compiler {compiler} not found in {bin_dir}")
            env["NVCC"] = str(bin_dir / compiler)
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
        elif os.name != "nt" and not env.get("NVCC") and not shutil.which("nvcc"):
            standard = Path("/usr/local/cuda/bin/nvcc")
            if standard.is_file():
                env["NVCC"] = str(standard)
                env["PATH"] = str(standard.parent) + os.pathsep + env.get("PATH", "")
    return [str(python), "-I", "-u", str(Path(__file__).with_name("backend.py")), device], env


_worker = None
_worker_key = None
_idle_since = 0.


def _stop_worker():
    global _worker
    if _worker is None:
        return
    process, _worker = _worker, None
    process.stdin.close()
    if process.poll() is None:
        process.kill()
    process.wait()


def _expire_worker():
    if _worker is None:
        return None
    if _job is None and time.monotonic() - _idle_since >= 90:
        _stop_worker()
        return None
    return 2.


def _request(command, env, folder):
    global _worker, _worker_key
    key = (tuple(command[:5]), env.get("NVCC"), env.get("CUDA_VISIBLE_DEVICES"))
    if _worker is not None and (_worker_key != key or _worker.poll() is not None):
        _stop_worker()
    if _worker is None:
        _worker = subprocess.Popen(
            [*command[:4], "--worker"], env=env, cwd=Path(command[3]).parent,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=(os.name == "posix"),
        )
        _worker_key = key
    try:
        payload = json.dumps([str(folder), command[4:]]) + "\n"
        _worker.stdin.write(payload.encode("ascii"))
        _worker.stdin.flush()
        if not bpy.app.timers.is_registered(_expire_worker):
            bpy.app.timers.register(_expire_worker, first_interval=2., persistent=True)
    except Exception:
        _stop_worker()
        raise
    return _worker


class Job:
    def __init__(self, destination):
        self.destination = destination
        self.temporary = tempfile.TemporaryDirectory(
            prefix=".texmesh2gs-", dir=destination.parent if destination else None,
        )
        self.directory = Path(self.temporary.name)
        self.log = self.directory / "backend.log"
        self.offset = 0
        self.last_line = ""
        self.partial = ""
        self.process = None
        self.cancel_time = None
        self.started = time.monotonic()
        self.status = "Checking the backend"
        self.done = self.total = self.points = 0
        self.unit = "faces"
        self.last_change = self.started
        self.queue = None
        self.object_name = ""
        self.completed = self.warnings = 0

    def launch(self, command, env, reuse=False):
        self.reuse = reuse
        if reuse:
            self.log.touch()
            self.process = _request(command, env, self.directory)
            return
        _stop_worker()
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(
                command, env=env, cwd=self.directory, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"),
            )

    def poll(self):
        if not self.reuse:
            return self.process.poll()
        # Check process status first, so a completion published just before
        # exit cannot be mistaken for a crashed worker.
        code = self.process.poll()
        marker = self.directory / "finished"
        if marker.is_file():
            return int(marker.read_text(encoding="ascii"))
        return None if code is None else (code or 1)

    def read_progress(self):
        with self.log.open("rb") as log:
            log.seek(self.offset)
            data = log.read(65536)
            self.offset = log.tell()
        lines = (self.partial + data.decode("utf-8", errors="replace")).split("\n")
        self.partial = lines.pop()
        for line in lines:
            if line.strip():
                self.last_line = line.strip()
            if line.startswith("TexMesh2GS {"):
                data = json.loads(line.removeprefix("TexMesh2GS "))
                self.status = data["stage"]
                self.done, self.total = data["done"], data["total"]
                self.unit = data["unit"]
                self.points = data["points"] if self.status == "Complete" else max(self.points, data["points"])
                self.completed = data.get("completed", self.completed)
                self.object_name = data.get("name", self.object_name)
                self.warnings = data.get("warnings", self.warnings)
                if "object_points" in data:
                    settings = bpy.context.window_manager.texmesh2gs
                    points = data["object_points"]
                    row = settings.objects[self.completed - 1]
                    row.result = f"{points:,}" if points else "Skipped"
                    settings.object_index = min(self.completed, len(settings.objects) - 1)
                self.last_change = time.monotonic()
            elif line.startswith("local_observation ") and not self.total:
                self.status = line.removeprefix("local_observation ").strip()
                self.last_change = time.monotonic()

    def signal(self, force=False):
        if self.process is None:
            return
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif self.process.poll() is None:
                if force:
                    self.process.kill()
                else:
                    self.process.terminate()
        except ProcessLookupError:
            pass

    def cleanup(self):
        self.temporary.cleanup()

    def save_log(self, failure=False):
        report = self.directory / "objects.txt"
        with tempfile.NamedTemporaryFile(prefix="texmesh2gs-", suffix=".txt", delete=False) as log:
            for path in (report, self.log) if failure else (report,):
                if path.is_file():
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, log)
        return Path(log.name)


_job = None
_status = ""
_output = None
_diagnostics = None


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _finish(job, code):
    global _status, _output, _diagnostics
    if job.cancel_time is not None:
        job.signal(force=True)
        _status = "Cancelled."
    elif code:
        with job.log.open("rb") as log:
            log.seek(max(0, job.log.stat().st_size - 16384))
            tail = log.read().decode("utf-8", errors="replace").strip().splitlines()
        reason = tail[-1].strip() if tail else ""
        if code < 0:
            reason = f"Backend terminated by signal {-code} during {job.status}."
            if code == -9:
                reason += " Check available RAM and try a smaller selection."
        elif not reason or reason.startswith("TexMesh2GS {"):
            reason = f"Backend exited with code {code} during {job.status}."
        if job.object_name and job.object_name not in reason:
            reason = f"{job.object_name}: {reason}"
        _status = f"Failed. {reason}"
        _diagnostics = job.save_log(failure=True)
    elif job.destination:
        # The conversion ran in the same directory tree. Linking the complete
        # file fails atomically if someone created the destination in the meantime.
        os.link(job.directory / "result" / "model.ply", job.destination)
        _output = job.destination
        _status = "Conversion complete."
        if job.queue:
            meshes = "mesh" if job.completed == 1 else "meshes"
            _status += f" {job.completed:,} {meshes} processed, {job.points:,} Gaussians."
        if job.warnings:
            warnings = "warning" if job.warnings == 1 else "warnings"
            _status += f" {job.warnings:,} {warnings}. See the object report."
        if job.queue or job.warnings:
            try:
                _diagnostics = job.save_log()
            except OSError as exc:
                _status += f" Could not save the object report. {exc}"
    else:
        _status = job.last_line or "Backend check complete."


def _tick():
    global _job, _status, _idle_since
    job = _job
    try:
        job.read_progress()
        code = job.poll()
        if code is None:
            if job.cancel_time is not None and time.monotonic() - job.cancel_time > 2:
                job.signal(force=True)
            if job.queue and job.cancel_time is None:
                job.queue.feed(bpy.context)
            _redraw()
            return 0.04 if job.queue else 0.25
        # Consume the last event even if the worker exited during read_progress.
        while job.offset < job.log.stat().st_size:
            job.read_progress()
        _finish(job, code)
    except Exception as exc:
        job.signal(force=True)
        job.process.wait()
        _status = f"Failed. {exc}"
    _idle_since = time.monotonic()
    if job.reuse and (job.cancel_time or _status.startswith("Failed")):
        _stop_worker()
    _job = None
    if job.queue and _output is None:
        settings = bpy.context.window_manager.texmesh2gs
        for row in settings.objects:
            if row.result == "Queued":
                row.result = "Cancelled" if job.cancel_time else "Unfinished"
    try:
        job.cleanup()
    except OSError as exc:
        _status += f" Temporary files could not be removed from {job.directory}. {exc}"
    _redraw()
    return None


def _shutdown():
    global _job
    if _job is not None:
        _job.signal(force=True)
        if _job.process is not None:
            _job.process.wait()
        _job.cleanup()
        _job = None
    _stop_worker()
    if bpy.app.timers.is_registered(_expire_worker):
        bpy.app.timers.unregister(_expire_worker)


@persistent
def _before_load(_):
    global _status, _output, _diagnostics
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _shutdown()
    _status, _output, _diagnostics = "", None, None


def _start(operator, context, convert):
    global _job, _status, _output, _diagnostics
    if _job is not None:
        operator.report({"WARNING"}, "TexMesh2GS is already running.")
        return {"CANCELLED"}
    settings = context.window_manager.texmesh2gs
    settings.objects.clear()
    settings.object_index = 0
    _status, _output, _diagnostics = "", None, None
    job = None
    try:
        command, env = _backend(context, settings.device)
        if not settings.adaptive:
            command.append("--classic")
        if settings.world_lighting:
            command.append("--world-lighting")
        destination = None
        if convert:
            if not settings.output.strip():
                raise ValueError("Choose an output PLY file.")
            destination = _absolute_path(settings.output)
            if destination.suffix.lower() != ".ply":
                raise ValueError("Choose an output file ending in .ply.")
            if os.path.lexists(destination):
                raise FileExistsError(f"Output already exists at {destination}")
        job = Job(destination)
        if convert:
            objects = input_objects(context, settings.scope)
            if settings.per_object:
                override = settings.scope == "SCENE" and settings.override_detail
                job.queue = ObjectQueue(context, objects, job.directory, settings.world_lighting,
                                        settings.selected_detail if override else None)
                for name, _ in job.queue.items:
                    settings.objects.add().name = name
                command.extend(["--objects", str(len(objects))])
                if settings.scene_scale and len(objects) > 1:
                    command.extend(["--scene-extent", str(bounds(objects))])
            else:
                source = job.directory / "selection.blend"
                write_snapshot(context, source, objects=objects, world_lighting=settings.world_lighting)
                command.extend(["--source", str(source)])
            command.extend(["--output", str(job.directory / "result"),
                            "--detail", str(settings.detail), "--bake-size", settings.bake_size])
            job.status = f"Starting {settings.device.upper()} conversion"
        job.launch(command, env, context.preferences.addons[__package__].preferences.keep_alive)
    except Exception as exc:
        settings.objects.clear()
        if job is not None:
            job.cleanup()
        _status = f"Failed. {exc}"
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    _job = job
    bpy.app.timers.register(_tick, first_interval=0.1, persistent=True)
    _redraw()
    return {"FINISHED"}


class TEXMESH2GS_OT_convert(bpy.types.Operator):
    bl_idname = "texmesh2gs.convert"
    bl_label = "Convert Selected Meshes"
    bl_description = "Convert meshes in the chosen scope, including current edits and modifiers"

    def execute(self, context):
        return _start(self, context, convert=True)


class TEXMESH2GS_OT_check(bpy.types.Operator):
    bl_idname = "texmesh2gs.check_backend"
    bl_label = "Check Backend"
    bl_description = "Check dependencies for the selected device"

    def execute(self, context):
        return _start(self, context, convert=False)


class TEXMESH2GS_OT_cancel(bpy.types.Operator):
    bl_idname = "texmesh2gs.cancel"
    bl_label = "Cancel"

    def execute(self, context):
        if _job is None or _job.cancel_time is not None:
            return {"CANCELLED"}
        _job.cancel_time = time.monotonic()
        _job.signal()
        _redraw()
        return {"FINISHED"}


class TEXMESH2GS_PT_panel(bpy.types.Panel):
    bl_label = "TexMesh2GS"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TexMesh2GS"

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.texmesh2gs
        inputs = layout.column(align=True)
        inputs.enabled = _job is None
        inputs.prop(settings, "scope", expand=True)
        inputs.prop(settings, "per_object")
        if settings.per_object:
            inputs.prop(settings, "scene_scale")
        inputs.label(text="Output PLY")
        inputs.prop(settings, "output", text="")
        inputs.prop(settings, "device")
        inputs.prop(settings, "detail")
        inputs.prop(settings, "adaptive")
        if settings.scope == "SCENE" and settings.per_object:
            inputs.prop(settings, "override_detail")
            if settings.override_detail:
                inputs.prop(settings, "selected_detail")
        inputs.prop(settings, "bake_size")
        inputs.prop(settings, "world_lighting")
        label = "Convert Visible Scene" if settings.scope == "SCENE" else "Convert Selected Meshes"
        inputs.operator("texmesh2gs.convert", text=label)
        inputs.operator("texmesh2gs.check_backend")
        width = max(16, int((context.region.width / context.preferences.system.ui_scale - 50) / 8))
        if _job is not None:
            elapsed = int(time.monotonic() - _job.started)
            if _job.queue:
                count = len(_job.queue.items)
                layout.progress(factor=_job.completed / count, type="BAR",
                                text=f"{_job.completed:,} / {count:,} objects")
                if _job.object_name:
                    for line in textwrap.wrap(_job.object_name, width=width):
                        layout.label(text=line)
            message = "Cancelling" if _job.cancel_time is not None else _job.status
            for line in textwrap.wrap(f"{message} ({elapsed}s)", width=width):
                layout.label(text=line)
            if _job.total:
                layout.progress(factor=_job.done / _job.total, type="BAR",
                                text=f"{_job.done:,} / {_job.total:,} {_job.unit}")
            if _job.points:
                layout.label(text=f"{_job.points:,} Gaussians")
            quiet = int(time.monotonic() - _job.last_change)
            if quiet >= 3 and _job.cancel_time is None:
                layout.label(text=f"Last update {quiet}s ago", icon="TIME")
            if _job.destination is not None:
                for line in textwrap.wrap(str(_job.destination), width=width):
                    layout.label(text=line)
            layout.operator("texmesh2gs.cancel")
        elif _status:
            for line in textwrap.wrap(_status, width=width):
                layout.label(text=line)
            if _output is not None:
                for line in textwrap.wrap(str(_output), width=width):
                    layout.label(text=line)
                layout.operator("wm.path_open", text="Open Output Folder").filepath = str(_output.parent)
            if _diagnostics is not None:
                for line in textwrap.wrap(str(_diagnostics), width=width):
                    layout.label(text=line)
                label = "Open Object Report" if _output else "Open Backend Log"
                layout.operator("wm.path_open", text=label).filepath = str(_diagnostics)
        if settings.objects:
            layout.prop(settings, "show_objects", icon="TRIA_DOWN" if settings.show_objects
                        else "TRIA_RIGHT", emboss=False)
            if settings.show_objects:
                layout.template_list("TEXMESH2GS_UL_objects", "", settings, "objects",
                                     settings, "object_index", rows=4)


_CLASSES = (
    TexMesh2GSPreferences, TexMesh2GSResult, TEXMESH2GS_UL_objects,
    TexMesh2GSSettings, TEXMESH2GS_OT_convert,
    TEXMESH2GS_OT_check, TEXMESH2GS_OT_cancel, TEXMESH2GS_PT_panel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.texmesh2gs = PointerProperty(type=TexMesh2GSSettings)
    bpy.app.handlers.load_pre.append(_before_load)
    atexit.register(_shutdown)


def unregister():
    atexit.unregister(_shutdown)
    bpy.app.handlers.load_pre.remove(_before_load)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _shutdown()
    del bpy.types.WindowManager.texmesh2gs
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
