# TexMesh2GS

TexMesh2GS converts textured Blender meshes into 3D Gaussians without training. It adapts surface sampling to local viewing distance and texture detail.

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

Use 64-bit Python 3.13. On Windows x64, the preview wheel includes the four CPU DLLs. Download the wheel from the [Windows x64 workflow](https://github.com/CHU-ZP/TexMesh2GS/actions/workflows/windows.yml?query=branch%3Afeature%2Fwindows-x64), extract it, and run this command in PowerShell.

```powershell
py -3.13 -m pip install (Get-Item .\mesh2gs-*-win_amd64.whl).FullName
```

Linux uses a C++17 compiler to build the CPU kernels on first use. The following command installs the published Linux package from PyPI.

```bash
python -m pip install mesh2gs
texmesh2gs scene.blend --output-dir output --detail 1 --device auto
```

CUDA geometry conversion requires an NVIDIA GPU, its driver and a CUDA Toolkit compatible with the GPU. On Windows, start an x64 Native Tools Command Prompt with `cl` and `nvcc` on PATH to compile the CUDA kernels on first use. The Windows preview has been tested on an RTX 5090 D v2 with CUDA Toolkit 13.3 and Visual Studio 2022 Build Tools.

Use `python -m pip install .` to install from a source checkout. On Linux, the `mesh2gs[pbr-cuda]` extra installs the PyTorch dependency. For PBR relighting on a Windows GPU, install a CUDA build of PyTorch in the same Python environment. [PyTorch installation options](https://pytorch.org/get-started/locally/).

Select a backend with `--device auto|cpu|cuda`.

Increase `--detail` (also available as `--distance-scale`) to preserve finer detail: `2` halves the estimated viewing distance, and `0.5` doubles it.

The command writes `model.ply` and source-triangle correspondence data. See the [algorithm](docs/algorithm.md).

## License

[GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES).
