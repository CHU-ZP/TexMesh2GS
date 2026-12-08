# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It adapts surface sampling to local viewing distance and texture detail, without input cameras or a global point budget.

[PBR-to-SH relighting](docs/pbr-sh-transfer.md) converts PBR materials and incident lighting into view-dependent Gaussian colors using shared spherical harmonic transfer matrices.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat).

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

## Quick start

Requires Linux, Python 3.13 and a C++17 compiler. CUDA acceleration additionally requires an NVIDIA GPU and CUDA Toolkit with `nvcc`.

```bash
python -m pip install mesh2gs
texmesh2gs scene.blend --output-dir output --detail 1 --device auto
```

Install from [PyPI](https://pypi.org/project/mesh2gs/) or use `python -m pip install .` from a source checkout. For CUDA-accelerated PBR relighting, install `mesh2gs[pbr-cuda]`.

Select a backend with `--device auto|cpu|cuda`.

Increase `--detail` (also available as `--distance-scale`) to preserve finer detail: `2` halves the estimated viewing distance, and `0.5` doubles it.

The command writes `model.ply` and source-triangle correspondence data. See the [algorithm](docs/algorithm.md).

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
