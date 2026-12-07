# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It subdivides triangles using geometry, local texture variation, and covariance-weighted cut directions. CPU and CUDA backends use the same fixed parameters.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat).

## Quick start

Requires Linux, Python 3.13, and a C++17 compiler. CUDA requires an NVIDIA GPU and `nvcc`.

```bash
python -m pip install .
texmesh2gs scene.blend --output-dir output --device auto
```

Use a UV-mapped mesh with image textures or constant base colors. The command writes `model.ply` and records which source triangle each Gaussian came from.

See the [algorithm](docs/algorithm.md) and [benchmarks](docs/benchmarks.md).

## License

TexMesh2GS is licensed under [GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES) for the Reference LAPACK license.
