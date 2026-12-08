# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It estimates local observation distances from mesh geometry and free space, then adaptively subdivides triangles using projected pixel size and covariance-weighted texture variation.

- Camera-free initialization with automatic detail control.
- CPU and CUDA backends using the same algorithm.
- Source-triangle and barycentric correspondence for each Gaussian.
- PBR-to-SH relighting using illumination-independent materials and reusable spherical harmonic transfer matrices.

## Installation

Requires Linux, Python 3.13 and a C++17 compiler. CUDA geometry acceleration requires an NVIDIA GPU and CUDA Toolkit with `nvcc`.

```bash
pip install texmesh2gs
```

For CUDA-accelerated PBR relighting, install CUDA-enabled PyTorch using the optional dependency:

```bash
pip install "texmesh2gs[pbr-cuda]"
```

## Usage

```bash
texmesh2gs scene.blend --output-dir output --detail 1 --device auto
```

Use `--device cpu` or `--device cuda` to select a backend. The output includes `model.ply` and source-triangle correspondence data.

For PBR material extraction and relighting:

```bash
texmesh2gs-pbr table transfer.npz
texmesh2gs-pbr initialize scene.blend output --table transfer.npz --device auto
texmesh2gs-pbr relight output/pbr light.json relit.ply --device cpu
```

See the [repository](https://github.com/CHU-ZP/TexMesh2GS) for rendering comparisons, the [algorithm](https://github.com/CHU-ZP/TexMesh2GS/blob/main/docs/algorithm.md) for initialization, and the [PBR-to-SH guide](https://github.com/CHU-ZP/TexMesh2GS/blob/main/docs/pbr-sh-transfer.md) for lighting formats and commands.
