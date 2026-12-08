# Validation and performance

The same local-observation algorithm runs on both CPU and CUDA. The results below use the default detail parameter (1.0), without a point-count cap or input camera poses.

## CPU and CUDA initialization

We evaluated four indoor scenes and two individual objects with 16 fixed rendering cameras per asset. Initialization times include Blender extraction, local observation estimation, subdivision, Gaussian fitting and writing the output files. First-time native compilation is excluded. The CPU backend used eight native worker threads on an Intel Xeon Platinum 8350C; the CUDA backend used one NVIDIA A800. Timings are single runs on a shared server.

| Asset | CPU Gaussians | CUDA Gaussians | CPU time (s) | CUDA time (s) | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAGE D | 2,518,264 | 2,518,264 | 37.89 | 36.92 | 26.30 | 0.9001 |
| SAGE F | 2,522,262 | 2,522,262 | 39.61 | 38.51 | 27.43 | 0.8794 |
| HyperScene H2 | 2,274,528 | 2,274,528 | 26.99 | 26.72 | 22.27 | 0.8367 |
| HyperScene H3 | 36,652,350 | 36,652,284 | 307.16 | 314.70 | 19.75 | 0.7067 |
| Sailboat | 447,795 | 447,795 | 17.06 | 17.48 | 26.14 | 0.9490 |
| Tree | 112,536 | 112,536 | 4.40 | 4.14 | 26.38 | 0.9492 |

CPU and CUDA produced identical Gaussian counts, source-triangle assignments and rendered RGB images for five assets (80 views). H3 has 66 additional CPU Gaussians across a small number of source triangles because of numerical differences in ray intersections and subdivision. Its mean PSNR differs by less than 0.000001 dB across the 16 views, and the mean absolute RGB difference is approximately 9.0e-9 on a [0, 1] scale.

All six CUDA models and all of their source-triangle metadata files match the pre-CPU CUDA reference byte for byte.

## Detail control

Changing the estimated observation distance controls the detail level without changing the input mesh. The following CUDA results use the same evaluation cameras.

| Asset | Detail | Gaussians | PSNR (dB) |
| --- | ---: | ---: | ---: |
| H2 | 0.5 | 703,030 | 19.68 |
| H2 | 1.0 | 2,274,528 | 22.27 |
| H2 | 2.0 | 7,474,950 | 24.66 |
| H3 | 0.5 | 9,186,711 | 17.18 |
| H3 | 1.0 | 36,652,284 | 19.75 |
| Tree | 0.5 | 57,431 | 25.75 |
| Tree | 1.0 | 112,536 | 26.38 |
| Tree | 2.0 | 297,764 | 26.88 |

Uniform rescaling tests at factors 0.1 and 10 preserved the subdivision count for a synthetic cube. Tests on the two individual assets also preserved source-face sampling under rescaling.

## Installation and reproducibility

- CPU-only initialization with CUDA devices hidden and the CUDA compiler disabled: 57 tests passed; 15 CUDA-specific cases skipped.
- CUDA-enabled environment: 76 tests passed.
- A wheel and source distribution were built successfully. The installed wheel automatically selected CPU and converted the included textured mesh with CUDA hidden and the CUDA compiler disabled.

The benchmark assets and their reference images are not distributed. Generate a small textured mesh and test both backends locally:

```bash
python examples/make_demo.py demo.blend
python examples/benchmark_backends.py demo.blend outputs/benchmark
```

The script records initialization time, counts, model hashes and source-face correspondence agreement.
