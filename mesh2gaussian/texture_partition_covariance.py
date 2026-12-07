"""Fixed covariance-weighted initializer with strict numerical fallback."""
from pathlib import Path
import subprocess

from .texture_partition_initialization import initialize_texture_partition
from .texture_partition_v1 import (
    ALGORITHM as BASE_ALGORITHM, CPU_ACCELERATION as BASE_CPU,
    CUDA_ACCELERATION as BASE_CUDA, Backend, resolve_backend, prepare_cuda,
)

VERSION = "texmesh2gs_covariance_exact_v1_20261207"
ALGORITHM = {
    **BASE_ALGORITHM,
    "experiment_direction": "balanced",
    "local_texture_rms": 8 / 255,
    "local_texture_min_extent_ratio": 1e-5,
    "local_aspect_guard": 4.0,
}
CPU_ACCELERATION = {**BASE_CPU, "cuda_local_refinement": False}
CUDA_ACCELERATION = {**BASE_CUDA, "cuda_local_refinement": True}


def _profile(backend):
    flags = CUDA_ACCELERATION if backend.device == "cuda" else CPU_ACCELERATION
    return {
        "version": VERSION,
        "requested_device": backend.requested,
        "device": backend.device,
        "device_reason": backend.reason,
        "cuda_visible_device_count": backend.cuda_count,
        "cuda_arch": backend.cuda_arch,
        "algorithm": dict(ALGORITHM),
        "acceleration": dict(flags),
    }


def initialize_mesh2gaussian(source, output_dir, *, device="auto"):
    """Run the fixed covariance-weighted method on CPU or CUDA."""
    backend = resolve_backend(device)
    if backend.device == "cuda":
        try:
            prepare_cuda(backend)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            if device != "auto":
                raise
            backend = Backend(device, "cpu", f"CUDA setup failed; CPU fallback: {exc}")

    def run(b):
        flags = CUDA_ACCELERATION if b.device == "cuda" else CPU_ACCELERATION
        return initialize_texture_partition(
            source, output_dir, **ALGORITHM, **flags, initializer_profile=_profile(b)
        )

    try:
        return run(backend)
    except RuntimeError as exc:
        if (device != "auto" or backend.device != "cuda"
                or not str(exc).startswith("CUDA ") or Path(output_dir).exists()):
            raise
        return run(Backend(device, "cpu", f"CUDA execution failed; CPU fallback: {exc}"))
