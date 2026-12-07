# Validation and performance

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


## Release verification

The release package was checked against the fixed v1 reference implementation on both benchmark scenes. For each scene and each backend, the model PLY and all eight surface-metadata files had identical SHA-256 hashes to the corresponding reference outputs.

- CPU-only environment (CUDA devices hidden and compiler unavailable): 29 tests passed; 15 CUDA-specific tests skipped.
- CUDA-enabled environment (NVIDIA A800): all 44 tests passed.
- Both a Python wheel and a source distribution were built successfully. The installed wheel was exercised on the included synthetic textured mesh with both backends.
