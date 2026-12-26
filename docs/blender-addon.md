# TexMesh2GS for Blender

TexMesh2GS 1.4.0 converts selected meshes or the visible scene to one Gaussian PLY in world coordinates. The add-on runs the `mesh2gs` 1.7.0 backend in a separate Python process.

## Installation

Use a 64-bit Python 3.13 environment and install the [compiler prerequisites](package.md#installation) for your device. From the project root, run these commands to install the backend, build `dist/TexMesh2GS-Blender.zip` and print the path to the backend Python executable.

```sh
python -m pip install .
python blender_addon/build.py
python -c "import sys; print(sys.executable)"
```

If you already have the add-on ZIP and its matching wheel, install the wheel with `python -m pip install ./mesh2gs-1.7.0-py3-none-any.whl` and use the last command above to find the Python executable.

1. In Blender 4.2, open **Edit → Preferences → Add-ons**. Choose **Install from Disk** from the upper-right menu, select `TexMesh2GS-Blender.zip` and keep **Enable on Install** checked.
2. Expand **TexMesh2GS** and set **Backend Python** to the executable path printed above.
3. For CUDA, set **CUDA Toolkit** to the directory containing `bin/nvcc`. You can leave it empty if Blender can find `nvcc` on its PATH or under `/usr/local/cuda` on Linux. Save your preferences.

In the 3D Viewport, press **N**, open **TexMesh2GS**, select **CPU** or **CUDA** and click **Check Backend**. The first check may compile native kernels.

## Conversion

Choose a scope and a new **Output PLY** path in an existing directory. The destination must support hard links. The add-on publishes the PLY only after conversion succeeds and leaves existing files untouched.

| Scope | Objects included |
| --- | --- |
| **Selected** | One or more selected meshes. In Edit Mode the add-on exports each edited mesh in full. |
| **Visible Scene** | All visible, render-enabled meshes in the current view layer. This works with an empty selection. |

Click **Convert Selected Meshes** or **Convert Visible Scene**. The add-on captures unsaved edits, evaluated modifiers, world transforms and materials. It reads queued meshes as the job progresses, so finish editing before you start. Changing the frame, scene or view layer, or removing or renaming a queued object, can interrupt conversion.

- **One by One** processes meshes independently in batches and writes their points to one temporary PLY. Disable this option to estimate viewing distances across the full scene when it fits in memory. Preparing a full scene can pause the viewport.
- **Adaptive Sampling** groups small connected triangles with matching materials, UVs and normals and samples sharp edges more densely. Both sampling and per-object conversion are enabled by default. After sampling, the add-on checks visibility across all exported meshes, including objects from different batches. It uses temporary files for triangle and point mappings. The final check holds scene geometry and the projection data for one view in memory.
- **Detail** starts at 1. A value of 2 halves the estimated viewing distance and can increase the point count and file size. If an object has no samples, try a higher value.
- **Refine Large Surfaces** uses the scene bounds to adjust sampling on broad surfaces such as walls and floors. For a close-up, select the objects of interest, choose **Visible Scene** and enable **Custom Detail for Selection**. A higher value preserves finer texture detail on the selected objects.

The panel shows the current stage, elapsed time and Gaussian count. Expand **Object Progress** in **One by One** mode to see queued, completed and skipped meshes. Click **Cancel** to stop. After conversion, **Open Output Folder** locates the PLY and **Open Object Report** shows counts, timings and warnings. Joint conversion produces a report when there are warnings. If conversion fails, use **Open Backend Log** to inspect the error.

**Reuse Backend** keeps the Python process ready for repeat conversions. It exits after 90 seconds of inactivity, on cancellation or failure, or when you load another project. Disable this preference to release the worker after each conversion.

## Material and geometry support

The default output stores Base Color as degree-zero spherical harmonics (SH0). The add-on accepts external, packed and edited images. Convert sequences and tiled images to single images and realize geometry instances before export.

- **Textures.** The direct sampler supports a constant Principled BSDF color or an sRGB Image Texture with Flat projection, Linear interpolation and Repeat extension. It uses the render UV map or a named UV Map node. It also supports Texture Coordinate UV output and constant Point transforms in a Mapping node. Materials with nodes disabled use their diffuse color.
- **Missing UVs.** If a required UV map is missing, the direct sampler reads the texture at (0, 0) in a temporary copy and lists the object in the report. Add the missing UV map to restore the pattern.
- **Baking.** Cycles bakes procedural or mixed colors and other texture filters onto a temporary UV layer. Baking requires a free UV layer. Raise **Bake Size** from 256 up to 4096 pixels if patterns look blurry. The add-on reuses compatible bakes within a job.
- **Opacity.** The add-on skips meshes with no evaluated faces or only fully transparent shader slots. It samples linked Alpha inputs and approximates glass transmission without refraction or colored shadows. Overlapping Gaussians can make thin transparent surfaces look denser.
- **World Lighting (SH3).** This option uses surface normals, constant Metallic and Roughness values and the World background. Connect a Background shader with constant strength to World Output. Use a constant color or an equirectangular Environment Texture with its Vector input unconnected. CUDA lighting requires a CUDA build of PyTorch in the backend environment. Local lights, cast shadows and reflections of nearby objects are omitted.
