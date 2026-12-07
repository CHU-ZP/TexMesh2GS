"""Training-free textured-mesh to Gaussian initialization."""
from .texture_partition_covariance import initialize_mesh2gaussian, VERSION

__version__ = "1.1.0"
__all__ = ["initialize_mesh2gaussian", "VERSION", "__version__"]
