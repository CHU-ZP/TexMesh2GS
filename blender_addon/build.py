"""Build the legacy Blender add-on ZIP for installation from disk."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build(target):
    folder = Path(__file__).resolve().parent
    package = folder / "texmesh2gs_blender"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for source in sorted(package.glob("*.py")):
            archive.write(source, f"{package.name}/{source.name}")
        archive.write(folder.parent / "LICENSE", f"{package.name}/LICENSE")
    return target


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1] / "dist" / "TexMesh2GS-Blender.zip"))
