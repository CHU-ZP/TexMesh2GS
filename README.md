# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It adapts surface sampling to local viewing distance and texture detail.

[PBR-to-SH relighting](docs/pbr-sh-transfer.md) converts PBR materials and incident lighting into view-dependent Gaussian colors using shared spherical harmonic transfer matrices.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat).

## Blender add-on 1.3.0 and mesh2gs 1.6.0

The [TexMesh2GS add-on](docs/blender-addon.md) now exports selected meshes or the visible scene to a single Gaussian PLY directly from Blender.

- Track progress and Gaussian counts for each object. The add-on processes large scenes in batches and reuses the backend between conversions.
- Adaptive sampling preserves detail along edges. You can increase **Detail** for selected objects during a full-scene export.
- The add-on supports texture baking, opacity and optional World lighting. The object report lists skipped meshes and missing UV maps.

## Rendering comparison

### Individual objects

<p align="center">
  <img src="assets/demos/ship.gif" width="100%" alt="Ship, Mesh on the left and Gaussian on the right">
</p>

<p align="center">
  <img src="assets/demos/tree.gif" width="100%" alt="Tree, Mesh on the left and Gaussian on the right">
</p>

### Indoor scenes

<p align="center">
  <img src="assets/demos/h2.gif" width="100%" alt="H2, Mesh on the left and relit Gaussian on the right">
</p>

<p align="center">
  <img src="assets/demos/h3.gif" width="100%" alt="H3, Mesh on the left and relit Gaussian on the right">
</p>

## Relighting

Both lighting conditions use the same Gaussian geometry and opacity.

<p align="center">
  <img src="assets/demos/h2_relighting.gif" width="100%" alt="H2 Gaussian scene under bright lighting on the left and night lighting on the right">
</p>

## Quick start

For Blender, follow the [installation guide](docs/blender-addon.md#installation) to build the add-on and install the matching backend from this checkout.

For the standalone CLI, use 64-bit Python 3.13 on Linux or Windows. Install the published version from [PyPI](https://pypi.org/project/mesh2gs/).

```bash
python -m pip install mesh2gs
texmesh2gs scene.blend --output-dir output --detail 1 --device auto
```

The Windows x64 wheel includes the native CPU libraries and runs without a C++ compiler. Linux uses a C++17 compiler to build the CPU kernels on first use.

CUDA geometry conversion requires an NVIDIA GPU, its driver and a CUDA Toolkit compatible with the GPU. On Windows, start an x64 Native Tools Command Prompt with `cl` and `nvcc` on PATH to compile the CUDA kernels on first use. Windows support has been tested on an RTX 5090 D v2 with CUDA Toolkit 13.3 and Visual Studio 2022 Build Tools.

Use `python -m pip install .` to install from a source checkout. On Linux, the `mesh2gs[pbr-cuda]` extra installs the PyTorch dependency. For PBR relighting on a Windows GPU, install a CUDA build of PyTorch in the same Python environment. [PyTorch installation options](https://pytorch.org/get-started/locally/).

Select a backend with `--device auto|cpu|cuda`.

Increase `--detail` (also available as `--distance-scale`) to preserve finer detail: `2` halves the estimated viewing distance, and `0.5` doubles it.

The command writes `model.ply` and source-triangle correspondence data. See the [algorithm](docs/algorithm.md).

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
