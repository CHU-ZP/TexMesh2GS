# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. Version 1.2 estimates local observation distances from mesh geometry and free space, then adaptively subdivides triangles using projected pixel size and covariance-weighted texture variation. No camera poses or global point budget are required.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat).

## Rendering comparison

Each animation plays the Mesh camera path, wipes to the Gaussian rendering at the same view, and follows the path back before repeating.

<table>
  <tr>
    <th>Ship</th>
    <th>Tree</th>
  </tr>
  <tr>
    <td><img src="assets/demos/ship.gif" width="420" alt="Ship: Mesh and Gaussian comparison"></td>
    <td><img src="assets/demos/tree.gif" width="420" alt="Tree: Mesh and Gaussian comparison"></td>
  </tr>
  <tr>
    <th>Indoor scene H2</th>
    <th>Indoor scene H3</th>
  </tr>
  <tr>
    <td><img src="assets/demos/h2.gif" width="420" alt="H2: Mesh and Gaussian comparison"></td>
    <td><img src="assets/demos/h3.gif" width="420" alt="H3: Mesh and Gaussian comparison"></td>
  </tr>
</table>

## Quick start

Requires Linux, Python 3.13 and a C++17 compiler. The local-observation method requires an NVIDIA GPU and CUDA Toolkit with `nvcc`.

```bash
python -m pip install '.[cuda]'
texmesh2gs-local scene.blend --output-dir output --detail 1
```

Use `--detail 0.5` for twice the estimated observation distance or `--detail 2` for half the distance. Larger values preserve finer detail. The equivalent option is `--distance-scale`.

The original v1.1 Exact method remains available on CPU and CUDA:

```bash
python -m pip install .
texmesh2gs scene.blend --output-dir output --device auto
```

Both methods write `model.ply` and source-triangle correspondence data. See the [algorithm](docs/algorithm.md) and [benchmarks](docs/benchmarks.md).

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
