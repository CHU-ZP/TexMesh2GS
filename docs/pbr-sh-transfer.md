# PBR-to-SH transfer

TexMesh2GS stores illumination-independent materials and shading normals for each Gaussian. A reusable, factored spherical harmonic transfer table converts incident illumination into standard 3DGS SH coefficients.

## Model

The material follows the scalar glTF metallic-roughness profile: linear RGB base color, metalness, roughness and evaluated Mesh corner normals. Base color comes from the original area-integrated color. The normal at each Gaussian is interpolated with the stored source-triangle barycentric coordinates. The normal used for the Gaussian geometry remains unchanged.

If a retained triangle has a zero or nonfinite corner normal, extraction fills that corner with its evaluated polygon normal. If the polygon normal is also invalid, extraction computes an oriented geometric triangle normal in world coordinates. Extraction fails if neither provides a valid direction. The bundle manifest records the repaired triangle-corner count for each affected object. Valid corner normals and the stored Mesh correspondence are preserved.

Let $v$ and $i$ be directions from the surface to the camera and incident light. In a local frame whose third axis is the shading normal, the glTF dielectric/metal mixture is

$$
f_r(i,v)=(1-m)c(1-F_d)/\pi+(1-m)F_d S_r
       +m q S_r+mc(1-q)S_r,
$$

where $q=(1-|v\cdot h|)^5$, $F_d=0.04+0.96q$, and $S_r$ is the GGX microfacet specular BRDF without its Fresnel factor. $S_r$ uses the height-correlated Smith masking-shadowing term and squared perceptual roughness. The implementation bounds roughness below by 0.02 during BRDF integration.

For each of these four basis functions $K_b$ and each SH basis pair, the canonical transfer matrix entry is

$$
(T_b)_{qp}=\int_{S^2}Y_q(v)\int_{i_z>0}K_b(i,v)\,i_zY_p(i)\,d i\,d v.
$$

The initial table uses 65 roughness values, 48 outgoing Gauss-Legendre latitude nodes, and 64 by 128 deterministic incoming quadrature nodes. The GGX half-vector change of variables cancels the narrow distribution factor when integrating specular terms. Azimuthal symmetry reduces integration to one outgoing meridian. The default weighted projection emphasizes outgoing directions in the physical front hemisphere. A mirrored backside term with weight 0.02 stabilizes the SH extrapolation. For each basis operator, let $B$ be its front-side SH integral, $P$ the diagonal parity for reflection across the tangent plane, and $G$ the front-side SH Gram matrix. The output matrix is $(G+0.02 PGP)^{-1}(B+0.02 PB)$. The `mirror-front` policy uses equal front/back weights; the `two-sided` policy reverses the normal and uses illumination from the opposite hemisphere for back views.

A Gaussian stores its material and normal, while the bundle stores one shared table of four canonical matrices for each roughness value. Linear interpolation in the table and a weighted sum reconstruct its complete material operator. Let $D(R)$ map local SH coefficients to world SH coefficients, with $R$ taking local +Z to the shading normal. For one RGB channel,

$$
s=D(R)\big[(1-m)c T_1+(1-m)T_2+mT_3+mcT_4\big]D(R)^T a.
$$

The rotation code evaluates a finite harmonic polynomial on an invertible ring basis for each degree. This is an exact change of basis, not a directional radiance fit. Relighting evaluates only SH arithmetic, table lookups and matrix contractions. The table is independent of illumination and can be reused across scenes.

References: [glTF 2.0 BRDF implementation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation); [Sloan et al., Precomputed Radiance Transfer](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/prt.pdf).

## Usage

Install TexMesh2GS normally. CPU relighting uses NumPy. CUDA relighting uses CUDA-enabled PyTorch (tested with 2.11.0+cu128), also available through the `pbr-cuda` installation extra.

```bash
pip install -e .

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

# Bake the output SH for either of two illumination conditions.
texmesh2gs-pbr relight path/to/pbr light.json light.ply --device cuda
texmesh2gs-pbr relight path/to/pbr another_light.json another_light.ply --device cpu
```

The environment layout uses +Z as the northern pole and +X as azimuth zero. Alternatively, provide a JSON file containing `degree`, `color_space: "linear"`, and `coefficients` (a list of $(L+1)^2$ RGB triples in real 3DGS SH order), or a NumPy array containing the same coefficients. For an externally computed spatially varying incident light field, pass an `(N, (L+1)^2, 3)` NumPy array with `--local-light`.

For SAGE, the original layout can restore per-instance metalness and roughness without editing the source Blender file:

```bash
texmesh2gs-pbr attach path/to/init path/to/pbr --table transfer.npz \
    --sage-layout original_scene.zip
```

The source geometry, triangle order, original Gaussian PLY and correspondence are checked before writing the bundle. Object ID restoration follows the existing SAGE converter's duplicate-instance naming rule.

## Saved files and renderer convention

| File | Content |
|---|---|
| `base_model.ply` | Byte-identical original geometry and SH0 base color |
| `materials.npy` | 32 bytes per Gaussian: linear RGB, metalness, roughness, world shading normal |
| `transfer.npz` | Shared canonical four-basis transfer matrices and their integration settings |
| `material_groups.json` | Material source and face ranges |
| `surface_metadata/` | Original source triangle, UV and barycentric correspondence |
| `manifest.json` | Counts, source SHA256 and hashes for each payload |

The original bundle files remain unchanged during relighting. The output contains the same non-appearance PLY fields and conventional channel-major `f_rest_*` fields. The encoder changes the signs of odd SH bands because 3DGS uses camera-to-point directions. It subtracts the standard 0.5 DC offset.

Coefficients represent scene-linear radiance. Composite the splats in linear RGB, then apply the desired display transfer once to the image. A viewer that treats SH values as already gamma-encoded display colors will show a different brightness.

## Current profile

The implementation supports SH degrees 0–3 for both incident and outgoing light. The low-order projection limits very sharp environment highlights. The default global incident environment is shared by all points, so position-dependent shadowing and interreflection are not generated. A local incident SH array can supply these effects from another light transport computation. Linked metallic/roughness/normal textures are rejected by the scalar extractor. Emission, transmission and additional material layers are outside this profile.

## Local ceiling lights

The [ceiling-light example](../examples/ceiling_relighting) computes a spatially varying incident SH3 field directly from the source Mesh and an array of downward rectangular area lights. Each emitter is divided into a 4 × 4 grid. Each subrectangle contributes its solid angle multiplied by radiance and a visibility test against the Mesh. A constant RGB environment supplies ambient illumination.

The same transfer matrices convert this incident field to the outgoing SH3 coefficients. The H2 and H3 indoor examples use 55 and 67 lights, respectively, with emitter radiance 3.0. H2 uses the front-weighted transfer table, and H3 uses the two-sided table. The base color, metalness, roughness and shading normal are stored independently of lighting.

| Scene | Gaussians | Lights | Mean SH0 PSNR | Mean SH3 PSNR |
|---|---:|---:|---:|---:|
| H2 | 2,274,528 | 55 | 20.57 | 21.79 |
| H3 | 36,652,284 | 67 | 17.86 | 21.01 |

The reference evaluates the same shadowed area-light quadrature and the glTF GGX BRDF on the Mesh with two-sided normals and 2 × 2 pixel supersampling. The metrics cover four views of H2 and five views of H3 at 640 × 360. Both Gaussian models preserve the original non-appearance fields and material and transfer payload hashes.

## Validation

The A800 experiment uses nine spheres with metalness 0, 0.5, 1 and roughness 0.1, 0.35, 0.75, together with a SAGE indoor asset (D, 83 restored object materials) and a HyperScene indoor asset (H2). Two different smooth SH environment lights and two camera views are rendered for each asset. The Mesh reference evaluates the same glTF BRDF by direct directional integration. It uses opaque first-hit geometry without scene shadows or indirect light.

| Asset | Gaussian count | Lit SH0 PSNR | SH3 transfer PSNR |
|---|---:|---:|---:|
| Nine spheres | 540,864 | 27.26 | 30.12 |
| D | 2,518,264 | 27.28 | 27.55 |
| H2 | 2,274,528 | 22.76 | 23.69 |

For the spheres, mean foreground PSNR is 23.56 dB for lit SH0 and 33.78 dB for the front-weighted SH3 transfer. The SH0 baseline is the constant term of the equal-weight mirrored projection. For the three assets, all non-SH PLY fields remain bitwise identical to the original initialization; all saved material and matrix payload hashes are unchanged. The maximum relative matrix Frobenius error against the denser 96/128/256-node integration was 0.0731% over eight tested roughness values. CPU and CUDA results agree in the regression tests. The full test suite passed 67 CPU tests (22 device-dependent tests skipped) and 93 CUDA tests.
