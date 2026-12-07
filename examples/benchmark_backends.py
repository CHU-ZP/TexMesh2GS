"""Measure CPU and CUDA initialization of the same user-provided Blender scene."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scene = args.scene.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for device in ("cpu", "cuda"):
        dest = output / device
        tick = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "mesh2gaussian", str(scene), "--output-dir", str(dest), "--device", device],
            check=True,
        )
        report = json.loads((dest / "texture_partition_report.json").read_text())
        results[device] = {
            "seconds": report["timings_seconds"]["total"],
            "wall_seconds": time.perf_counter() - tick,
            "gaussians": report["gaussians"],
            "model_sha256": report["model_sha256"],
        }
    face_a = np.load(output / "cpu/surface_metadata/face.npy", mmap_mode="r")
    face_b = np.load(output / "cuda/surface_metadata/face.npy", mmap_mode="r")
    results["face_assignment_equal"] = bool(np.array_equal(face_a, face_b))
    results["speedup"] = results["cpu"]["seconds"] / results["cuda"]["seconds"]
    (output / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
