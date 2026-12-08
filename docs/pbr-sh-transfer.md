# PBR-to-SH transfer

TexMesh2GS converts PBR materials and incident light into standard 3DGS spherical harmonic (SH) coefficients using a shared transfer table.

## Model

Each Gaussian stores linear base color $c$, metallic $m$, roughness and an interpolated Mesh shading normal. Invalid corner normals are recovered from polygon or geometric triangle normals; repairs are recorded in `manifest.json`.

Let $v$ and $i$ be directions from the surface to the camera and incident light. In a local frame whose third axis is the shading normal, the glTF dielectric/metal mixture is

$$
f_r(i,v)=(1-m)c(1-F_d)/\pi+(1-m)F_d S_r
       +m q S_r+mc(1-q)S_r,
$$

Here $h=(i+v)/\|i+v\|$, $q=(1-|v\cdot h|)^5$, $F_d=0.04+0.96q$, and $S_r$ is the GGX specular BRDF without its Fresnel factor. It uses height-correlated Smith masking-shadowing and squared perceptual roughness. Perceptual roughness has a minimum of 0.02 before squaring.

For each of these four basis functions $K_b$ and each SH basis pair, the canonical transfer matrix entry is

$$
(T_b)_{qp}=\int_{S^2}Y_q(v)\int_{i_z>0}K_b(i,v)\,i_zY_p(i)\,d i\,d v.
$$

The table integrates four GGX basis functions at 65 roughness values. The default projection favors front-facing views with backside weight 0.02. Use `mirror-front` for equal front/back weights or `two-sided` for illumination evaluated on both sides.

Interpolate the matrices by roughness and rotate them to the Gaussian's shading frame. For each RGB channel, incident coefficients $a$ produce outgoing coefficients $s$:

$$
s=D(R)\big[(1-m)c T_1+(1-m)T_2+mT_3+mcT_4\big]D(R)^T a.
$$

Here $D(R)$ rotates the local SH basis to world coordinates. The table can be reused across scenes and lighting conditions.

References: [glTF 2.0 BRDF implementation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation); [Sloan et al., Precomputed Radiance Transfer](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/prt.pdf).

## Usage

Install `mesh2gs[pbr-cuda]` for CUDA relighting, which uses PyTorch. CPU relighting uses NumPy.

```bash
pip install mesh2gs

# Once, then reuse this table across all assets.
texmesh2gs-pbr table transfer.npz
# Optional: equal front/back mirrored projection for strongly two-sided surfaces.
# texmesh2gs-pbr table mirror.npz --backface mirror-front

# From a previously generated initialization directory:
texmesh2gs-pbr attach path/to/init path/to/pbr --table transfer.npz

# Or run geometry initialization and PBR extraction together:
texmesh2gs-pbr initialize scene.blend output --table transfer.npz --device cuda

# Project a linear RGB equirectangular HDR image stored as HxWx3 .npy.
texmesh2gs-pbr environment environment.npy light.json

# Bake the lighting into Gaussian SH coefficients.
texmesh2gs-pbr relight path/to/pbr light.json light.ply --device cuda
texmesh2gs-pbr relight path/to/pbr another_light.json another_light.ply --device cpu
```

The environment layout uses +Z as the northern pole and +X as azimuth zero. Alternatively, provide a JSON file containing `degree`, `color_space: "linear"`, and `coefficients` (a list of $(L+1)^2$ RGB triples in real 3DGS SH order), or a NumPy array containing the same coefficients. For an externally computed spatially varying incident light field, pass an `(N, (L+1)^2, 3)` NumPy array with `--local-light`.

For SAGE, the original layout can restore per-instance metallic and roughness without editing the source Blender file:

```bash
texmesh2gs-pbr attach path/to/init path/to/pbr --table transfer.npz \
    --sage-layout original_scene.zip
```

Extraction checks source geometry and Gaussian correspondence before writing the bundle.

## Saved files and renderer convention

| File | Content |
|---|---|
| `base_model.ply` | Byte-identical original geometry and SH0 base color |
| `materials.npy` | 32 bytes per Gaussian: linear RGB, metallic, roughness, world shading normal |
| `transfer.npz` | Shared canonical four-basis transfer matrices and their integration settings |
| `material_groups.json` | Material source and face ranges |
| `surface_metadata/` | Original source triangle, UV and barycentric correspondence |
| `manifest.json` | Counts, source SHA256 and hashes for each payload |

Relighting preserves geometry and writes standard channel-major `f_rest_*` fields. The encoder applies the 3DGS camera-to-point direction convention and 0.5 DC offset.

SH coefficients represent linear radiance. Composite in linear RGB, then apply the display transform; treating SH values as gamma-encoded colors changes the brightness.

## Current profile

The implementation supports SH degrees 0–3 for both incident and outgoing light. The low-order projection limits very sharp environment highlights. The default global incident environment is shared by all points, so position-dependent shadowing and interreflection are not generated. A local incident SH array can supply these effects from another light transport computation. Linked metallic/roughness/normal textures are rejected by the scalar extractor. Emission, transmission and additional material layers are outside this profile.

## Local ceiling lights

The [ceiling-light example](../examples/ceiling_relighting) computes a spatially varying incident SH3 field directly from the source Mesh and an array of downward rectangular area lights. Each emitter is divided into a 4 × 4 grid. Each subrectangle contributes its solid angle multiplied by radiance and a visibility test against the Mesh. A constant RGB environment supplies ambient illumination.

The transfer table converts this local incident field into Gaussian SH3 coefficients.
