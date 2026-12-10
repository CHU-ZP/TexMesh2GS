"""Build the Windows CPU DLLs inside the platform wheel."""
import os
from pathlib import Path
import platform
import runpy
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return os.name == "nt"


class BuildPython(build_py):
    def run(self):
        super().run()
        if os.name != "nt":
            return
        if platform.machine().lower() not in {"amd64", "x86_64"}:
            raise RuntimeError("The Windows build requires x64 Python")
        from setuptools._distutils.compilers.C import msvc
        variables = msvc._get_vc_env("x64")
        # Preserve SystemRoot, TEMP and other variables needed by the compiler.
        env = {key.upper(): value for key, value in os.environ.items()}
        env.update({key.upper(): value for key, value in variables.items()})
        native = runpy.run_path(str(Path(__file__).parent / "mesh2gaussian/native_build.py"))
        target = Path(self.build_lib) / "mesh2gaussian/_native"
        target.mkdir(parents=True, exist_ok=True)
        for kind in native["SOURCES"]:
            native["compile_library"](kind, "cpu", target / (kind + ".dll"), env=env)


setup(distclass=PlatformDistribution, cmdclass={"build_py": BuildPython})
