"""Training-free textured-mesh to Gaussian initialization."""

__version__ = "1.5.0.dev0"
LOCAL_OBSERVATION_VERSION = "texmesh2gs_local_observation_v1_20261208"
VERSION = LOCAL_OBSERVATION_VERSION


def initialize_local_observation(source, output_dir, *, detail=1.0, width=1280, fov=70.0, device="auto"):
    """Run the current camera-free method with CPU or CUDA acceleration."""
    import math
    import subprocess
    from pathlib import Path

    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if not math.isfinite(detail) or detail <= 0:
        raise ValueError("detail must be positive and finite")
    if not math.isfinite(width) or width <= 0 or not math.isfinite(fov) or not 0 < fov < 180:
        raise ValueError("width must be positive; horizontal fov must be in (0, 180)")
    from .texture_partition_v1 import resolve_backend, prepare_cuda
    from .local_observation import initialize

    backend = resolve_backend(device)
    selected = backend.device
    if selected == "cuda":
        try:
            prepare_cuda(backend)
        except (OSError, RuntimeError, subprocess.CalledProcessError):
            if device != "auto":
                raise
            selected = "cpu"
    if selected == "cpu":
        from .local_cpu import prepare_cpu
        prepare_cpu()
    try:
        return initialize(source, output_dir, detail=detail, width=width, fov=fov, device=selected)
    except RuntimeError as exc:
        # Auto selection may retry a failed CUDA-specific operation, without
        # changing algorithms or overwriting a completed model.
        if (device != "auto" or selected != "cuda" or Path(output_dir).exists()
                or not str(exc).startswith("CUDA ")):
            raise
        from .local_cpu import prepare_cpu
        prepare_cpu()
        return initialize(source, output_dir, detail=detail, width=width, fov=fov, device="cpu")


initialize_mesh2gaussian = initialize_local_observation

__all__ = ["initialize_mesh2gaussian", "initialize_local_observation",
           "VERSION", "LOCAL_OBSERVATION_VERSION", "__version__"]
