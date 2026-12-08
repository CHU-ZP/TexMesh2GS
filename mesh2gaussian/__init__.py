"""Training-free textured-mesh to Gaussian initialization."""
from .texture_partition_covariance import initialize_mesh2gaussian, VERSION

__version__ = "1.2.0"
LOCAL_OBSERVATION_VERSION = "texmesh2gs_local_observation_v1_20261208"


def initialize_local_observation(source, output_dir, *, detail=1.0, width=1280, fov=70.0, device="cuda"):
    """Run the fixed camera-free method. Requires the optional CUDA dependencies."""
    import math
    if device not in ("auto", "cuda"):
        raise ValueError("Local observation requires CUDA. Use covariance-exact for CPU.")
    if not math.isfinite(detail) or detail <= 0:
        raise ValueError("detail must be positive and finite")
    if not math.isfinite(width) or width <= 0 or not math.isfinite(fov) or not 0 < fov < 180:
        raise ValueError("width must be positive; horizontal fov must be in (0, 180)")
    from .texture_partition_v1 import resolve_backend, prepare_cuda
    backend = resolve_backend("cuda")
    try:
        from .local_observation import initialize
    except ModuleNotFoundError as exc:
        if exc.name == "warp":
            raise RuntimeError("Install the optional CUDA dependencies with pip install 'texmesh2gs[cuda]'") from exc
        raise
    prepare_cuda(backend)
    return initialize(source, output_dir, detail=detail, width=width, fov=fov)


__all__ = ["initialize_mesh2gaussian", "initialize_local_observation",
           "VERSION", "LOCAL_OBSERVATION_VERSION", "__version__"]
