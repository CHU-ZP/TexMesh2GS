# Validation and performance

## Covariance-weighted refinement (v1.1)

Four indoor scenes were evaluated at 16 fixed camera poses each. With local texture refinement and covariance-weighted cuts enabled, the resulting 4,128,234 Gaussians have identical source-triangle assignments in the CPU-recursive and strict CUDA implementations.

| Method | Gaussians | Mean PSNR | Mean SSIM |
| --- | ---: | ---: | ---: |
| Original v1 | 3,567,604 | 24.896 dB | 0.7499 |
| Covariance-weighted refinement | 4,128,234 | 25.376 dB | 0.7750 |

The CUDA implementation reduced the total initialization time for the same covariance-weighted method from 588.22 s (with CPU local recursion) to 67.74 s on an NVIDIA A800, an 8.68x speedup. The mean absolute difference between the 64 rendered RGB image pairs was approximately 1.4e-7 on a [0, 1] scale.

## Original v1 benchmarks

The fixed v1 implementation was evaluated on two textured indoor scenes using an NVIDIA A800 and a single CPU partition worker. The times below measure initialization, including mesh extraction and writing the PLY and surface metadata. First-time native compilation is excluded. Each scene was rendered at 16 identical camera poses in the validation environment.

| Scene | Gaussians | CPU time | CUDA time | CPU PSNR | CUDA PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAGE indoor scene | 961,977 | 67.85 s | 7.04 s | 25.2601 dB | 25.2601 dB |
| HyperScene indoor scene | 847,325 | 92.12 s | 6.94 s | 16.8465 dB | 16.8465 dB |

The two-scene aggregate speedup is 11.44x. The CPU and CUDA backends produced the same Gaussian counts and triangle assignments. The CPU-only initialization was tested with CUDA hidden and the CUDA compiler unavailable.

The benchmark scene files and original reference images are not distributed. The included example generates a synthetic textured scene for a reproducible smoke test. To benchmark a local scene, use:

```bash
python examples/benchmark_backends.py scene.blend outputs/benchmark
```

The script records initialization timings, counts, model hashes and source-face correspondence agreement. It does not render images.


## Original v1 release verification

The release package was checked against the fixed v1 reference implementation on both benchmark scenes. For each scene and each backend, the model PLY and all eight surface-metadata files had identical SHA-256 hashes to the corresponding reference outputs.

- CPU-only environment (CUDA devices hidden and compiler unavailable): 29 tests passed; 15 CUDA-specific tests skipped.
- CUDA-enabled environment (NVIDIA A800): all 44 tests passed.
- Both a Python wheel and a source distribution were built successfully. The installed wheel was exercised on the included synthetic textured mesh with both backends.
