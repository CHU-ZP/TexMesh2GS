# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It estimates local observation distances from mesh geometry and free space, then adaptively subdivides triangles using projected pixel size and covariance-weighted texture variation.

- Camera-free initialization with automatic detail control.
- CPU and CUDA backends using the same algorithm.
- Source-triangle and barycentric correspondence for each Gaussian.
- PBR-to-SH relighting using illumination-independent materials and reusable spherical harmonic transfer matrices.

## Installation

Use 64-bit Python 3.13. On Windows x64, the preview wheel includes the four CPU DLLs. Download the wheel from the [Windows x64 workflow](https://github.com/CHU-ZP/TexMesh2GS/actions/workflows/windows.yml?query=branch%3Afeature%2Fwindows-x64), extract it, and run this command in PowerShell.

```powershell
py -3.13 -m pip install (Get-Item .\mesh2gs-*-win_amd64.whl).FullName
```

Linux uses a C++17 compiler to build the CPU kernels on first use. The following command installs the published Linux package from PyPI.

```bash
pip install mesh2gs
```

CUDA geometry conversion requires an NVIDIA GPU, its driver and a CUDA Toolkit compatible with the GPU. On Windows, start an x64 Native Tools Command Prompt with `cl` and `nvcc` on PATH to compile the CUDA kernels on first use. The Windows preview has been tested on an RTX 5090 D v2 with CUDA Toolkit 13.3 and Visual Studio 2022 Build Tools.

For PBR relighting on a Windows GPU, install a CUDA build of PyTorch in the same Python environment. [PyTorch installation options](https://pytorch.org/get-started/locally/).

On Linux, the optional dependency installs PyTorch.

```bash
pip install "mesh2gs[pbr-cuda]"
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
