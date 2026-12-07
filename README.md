# Mesh2Gaussian

Mesh2Gaussian converts a textured Blender mesh scene directly into initialized 3D Gaussians, without training, camera images, or iterative parameter fitting. The output is a standard SH0 Gaussian PLY and a per-Gaussian correspondence to the source mesh.

The initializer uses adaptive, texture-aware subdivision within each triangle. Geometry and texture statistics determine the size and orientation of each Gaussian. The fixed v1 algorithm has CPU and CUDA implementations; both use the same thresholds, normalization, and reproducible face sampling.

## Installation

Tested on Linux x86-64 with Python 3.13, Blender Python (bpy) 5.2.2 and GCC 11.4. CUDA acceleration was validated using CUDA 12.8 on an NVIDIA A800.

Create a virtual environment with Python 3.13, then install the project:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The CPU backend requires a C++17 compiler (`g++` by default). The CUDA backend also requires an NVIDIA driver and a CUDA toolkit providing `nvcc`. The native libraries compile on first use and are cached under `~/.cache/mesh2gaussian`. Installation does not build CUDA kernels.

## Quick start

Generate a synthetic textured mesh scene:

```bash
python examples/make_demo.py outputs/demo.blend
```

Initialize Gaussians using the available backend:

```bash
mesh2gaussian outputs/demo.blend --output-dir outputs/demo_gaussians
```

Force CPU initialization, or select a visible CUDA device:

```bash
mesh2gaussian scene.blend --output-dir outputs/cpu --device cpu
CUDA_VISIBLE_DEVICES=0 mesh2gaussian scene.blend --output-dir outputs/cuda --device cuda
```

The default is `--device auto`: CUDA is used when the driver and compiler are available; otherwise the initializer runs on the CPU. Explicit `--device cpu` neither probes nor compiles CUDA. Output directories must be new.

You can also use `python -m mesh2gaussian` or the included `run_mesh2gaussian.sh` wrapper. The Python API returns the initialization report:

```python
from mesh2gaussian import initialize_mesh2gaussian

report = initialize_mesh2gaussian("scene.blend", "outputs/gaussians", device="auto")
print(report["gaussians"], report["device"])
```

## Input scenes

The input is a `.blend` file with render-enabled, evaluated mesh objects. Materials use a direct Principled BSDF with a constant Base Color or a directly connected RGB image texture. Textured objects must have an active UV map; image sampling uses linear filtering and repeat wrapping. External texture files must be accessible, or textures can be packed into the Blender file.

Realize instances before conversion. Complex material graphs, linked texture-coordinate transformations and non-mesh geometry are outside this initializer's supported input format. The initializer samples Base Color without lighting and produces SH degree 0.

## Method

1. Compute a local tangent frame for every nondegenerate source triangle.
2. Use mixed scene/mesh normalization to sample small triangles with area-proportional probability.
3. Adaptively bisect retained triangles using area, major-axis extent, and texture variance. Texture-driven splits use the local structure tensor to select candidate directions.
4. Compute each leaf's centroid, central covariance and mean linear RGB. Convert these quantities into the Gaussian center, tangent scales, orientation and SH0 color.

CPU kernels accelerate polygon clipping, moments and texture integration. CUDA batches independent geometry frontiers, texture statistics and quadrature, and final Gaussian packing. Rare numerical cases use the reference CPU operations.

See [algorithm and parameter definitions](docs/algorithm.md) and [benchmark results](docs/benchmarks.md).

## Output format

The output directory contains:

| File | Contents |
| --- | --- |
| `model.ply` | Binary little-endian SH0 Gaussian PLY: position, normal, SH DC, opacity logit, log scales and scalar-first quaternion. |
| `initialization_report.json` | Method version, chosen backend, source and model hashes, output schema. |
| `texture_partition_report.json` | Algorithm, acceleration settings, timing and subdivision statistics. |
| `area_sampling_report.json` | Compatibility alias for the detailed initialization report. |
| `surface_metadata/face.npy` | Source-triangle index of every Gaussian, in PLY row order. |
| `surface_metadata/barycentric.npy` | First two barycentric coordinates; the third is one minus their sum. |
| `surface_metadata/triangles.npy`, `uv.npy` | Evaluated world-space triangles and per-corner UV coordinates. |
| `surface_metadata/groups.json`, `chart.npy`, `loop_triangle.npy`, `boundary.npy` | Material/object group ranges, group and original loop-triangle indices, and per-Gaussian boundary flags. |

Only the PLY is needed by a compatible Gaussian viewer. Keep the correspondence files when the Gaussians will be associated with the source mesh later.

## Tests

```bash
python -m pip install ".[test]"
CUDA_VISIBLE_DEVICES="" python -m pytest -q
MESH2GS_TEST_CUDA=1 CUDA_VISIBLE_DEVICES=0 python -m pytest -q
```

The tests cover probability sampling, subdivision, native integration, CUDA texture queries, frame/parameter packing and CPU/CUDA fallback. The configuration used by the fixed v1 entry point is recorded in `configs/mesh2gaussian_texture_partition_v1.json`.
