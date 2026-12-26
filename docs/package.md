# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It estimates local observation distances from mesh geometry and free space, then adaptively subdivides triangles using projected pixel size and covariance-weighted texture variation.

- Camera-free initialization with automatic detail control.
- Automatic visibility checks to reduce color bleeding through thin surfaces on CPU and CUDA.
- Source-triangle and barycentric correspondence for each Gaussian.
- PBR-to-SH relighting using illumination-independent materials and reusable spherical harmonic transfer matrices.

## Installation

Use 64-bit Python 3.13 on Linux or Windows. Install from [PyPI](https://pypi.org/project/mesh2gs/).

```bash
python -m pip install mesh2gs
```

The Windows x64 wheel includes the native CPU libraries and runs without a C++ compiler. Linux uses a C++17 compiler to build the CPU kernels on first use.

CUDA geometry conversion requires an NVIDIA GPU, its driver and a CUDA Toolkit compatible with the GPU. On Windows, start an x64 Native Tools Command Prompt with `cl` and `nvcc` on PATH to compile the CUDA kernels on first use. Windows support has been tested on an RTX 5090 D v2 with CUDA Toolkit 13.3 and Visual Studio 2022 Build Tools.

For PBR relighting on a Windows GPU, install a CUDA build of PyTorch in the same Python environment. [PyTorch installation options](https://pytorch.org/get-started/locally/).

On Linux, the optional dependency installs PyTorch.

```bash
pip install "mesh2gs[pbr-cuda]"
```

## Usage

```bash
texmesh2gs scene.blend --output-dir output
```

Use `--device cpu` or `--device cuda` to select a backend. The output includes `model.ply` and source-triangle correspondence data.

For PBR material extraction and relighting:

```bash
texmesh2gs-pbr table transfer.npz
texmesh2gs-pbr initialize scene.blend output --table transfer.npz --device auto
texmesh2gs-pbr relight output/pbr light.json relit.ply --device cpu
```

See the [repository](https://github.com/CHU-ZP/TexMesh2GS) for rendering comparisons, the [algorithm](https://github.com/CHU-ZP/TexMesh2GS/blob/main/docs/algorithm.md) for initialization, and the [PBR-to-SH guide](https://github.com/CHU-ZP/TexMesh2GS/blob/main/docs/pbr-sh-transfer.md) for lighting formats and commands.
