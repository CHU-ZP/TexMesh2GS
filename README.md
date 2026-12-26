# TexMesh2GS — 3D Gaussian Splatting from Textured Meshes

TexMesh2GS converts textured Blender meshes to 3D Gaussian Splatting (3DGS) PLY files without training or camera poses. The [Blender add-on](docs/blender-addon.md) and [command-line tool](#quick-start) both support CPU and CUDA.

TexMesh2GS samples the mesh more densely where the estimated viewing distance is shorter or the texture has finer detail. Its [PBR-to-SH relighting tools](docs/pbr-sh-transfer.md) use shared spherical harmonic transfer matrices to compute view-dependent splat colors from materials and lighting.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat).

## Blender add-on 1.3.0 and mesh2gs 1.6.0

The [TexMesh2GS add-on](docs/blender-addon.md) uses `mesh2gs` 1.6.0 to convert one mesh, multiple selected meshes, or all visible, render-enabled meshes in the current view layer. Each conversion writes a single Gaussian PLY.

- During per-object conversion, the add-on shows each object's progress and Gaussian count. The object report lists skipped meshes and missing UV maps.
- Adaptive sampling on CPU and CUDA samples sharp edges more densely. You can increase **Detail** for selected objects during a full-scene export.
- The add-on processes large scenes in batches and reuses the backend between conversions.
- The add-on can bake materials with Cycles, export opacity, and include optional Blender World lighting.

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

### Optional visibility refinement (experimental, CUDA)

If colors from a wall bleed through a thin panel, try the [visibility refinement script](examples/visibility_refine.py). It compares mesh intersections with Gaussian contributions from up to 156 automatically generated views. It removes, shrinks or subdivides splats on opaque surfaces without training. Each child inherits its parent's color, so subdivision cannot recover missing texture detail.

Run the following commands from the repository root with a CUDA build of PyTorch and a compatible CUDA Toolkit. The script reads the full CLI output directory, including `report.json` and `surface_metadata/`, before PBR relighting.

```bash
python -m pip install . "gsplat==1.5.3"
texmesh2gs scene.blend --output-dir initial --device cuda
python -m examples.visibility_refine initial refined
```

Choose a new directory for `refined`. The script preserves `initial` and writes `refined/model.ply`, updated triangle correspondences and a report with the number of splats changed. Compare both models from several angles, as some views can lose detail.

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
