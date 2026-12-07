# Mesh2Gaussian

Training-free conversion of textured Blender meshes into 3D Gaussians. Mesh2Gaussian adaptively subdivides triangles using geometry and texture statistics, with CPU and CUDA support.

## Installation

Requires Linux, Python 3.13 and a C++17 compiler. CUDA acceleration requires an NVIDIA GPU and `nvcc`.

```bash
python -m pip install .
```

## Usage

```bash
mesh2gaussian scene.blend --output-dir output --device auto
```

Choose `auto`, `cpu` or `cuda`. The input scene must contain UV-mapped meshes with supported image textures or constant base colors. The output includes `model.ply` and Gaussian-to-mesh correspondence metadata.

To try a generated example:

```bash
python examples/make_demo.py demo.blend
mesh2gaussian demo.blend --output-dir demo_output
```

See [algorithm](docs/algorithm.md) and [benchmarks](docs/benchmarks.md) for details.
