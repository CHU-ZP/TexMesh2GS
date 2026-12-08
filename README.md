# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It estimates local observation distances from mesh geometry and free space, then adaptively subdivides triangles using projected pixel size and covariance-weighted texture variation. No camera poses or global point budget are required.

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

The indoor scenes use [PBR-to-SH relighting](docs/pbr-sh-transfer.md#local-ceiling-lights) with ceiling area lights.

<p align="center">
  <img src="assets/demos/h2.gif" width="100%" alt="H2, Mesh on the left and relit Gaussian on the right">
</p>

<p align="center">
  <img src="assets/demos/h3.gif" width="100%" alt="H3, Mesh on the left and relit Gaussian on the right">
</p>

## Quick start

Requires Linux, Python 3.13 and a C++17 compiler. CUDA acceleration additionally requires an NVIDIA GPU and CUDA Toolkit with `nvcc`.

```bash
python -m pip install .
texmesh2gs scene.blend --output-dir output --detail 1 --device auto
```

Use `--device cpu` or `--device cuda` to select a backend. Both use the same algorithm.

Use `--detail 0.5` for twice the estimated observation distance or `--detail 2` for half the distance. Larger values preserve finer detail. The equivalent option is `--distance-scale`.

The command writes `model.ply` and source-triangle correspondence data. See the [algorithm](docs/algorithm.md) and [benchmarks](docs/benchmarks.md).

## Experimental PBR-to-SH transfer

The research branch includes a reusable, illumination-independent material bundle and direct spherical-harmonic transport for relighting. See [PBR-to-SH transfer](docs/pbr-sh-transfer.md) for its formulation, file format and commands.

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
