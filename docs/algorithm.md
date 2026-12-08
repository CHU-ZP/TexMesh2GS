# TexMesh2GS algorithm

TexMesh2GS adaptively subdivides a textured mesh and fits one Gaussian to each final surface region.

## 1. Local observation distance

Estimate viewing distance from object size, nearby geometry and free space measured by surface rays. Interpolate the estimates within each object to obtain $d_0(x)$.

For detail parameter $q$, reference width $W=1280$ and horizontal field of view $\theta=70^\circ$, define the projected pixel density

$$
\rho(x)=\frac{qW}{2d_0(x)\tan(\theta/2)}.
$$

Larger $q$ preserves finer detail. Scaling the mesh scales $d_0$ by the same factor, preserving projected region sizes.

## 2. Adaptive subdivision

Sample small triangles of area $A$ with deterministic probability $p=\min(1,0.5A\rho^2)$. For each retained region, compute its area $A_R$, centroid and tangent-plane covariance $C_R$.

Let $\lambda_i$ denote the eigenvalues of $C_R$. The projected Gaussian radius is

$$
r=3\rho\,(0.65\sqrt{12\lambda_{\max}}).
$$

Filter textures with a linear-RGB mip pyramid, selecting resolution from the projected texel size.

| Criterion | Subdivision rule |
| --- | --- |
| Geometry | $r>32$ px |
| Texture | $r>4$ px, $A_R\rho^2>4$ px², UV span > 1 mip texel, and display-space texture RMS > $8/255$ |

Recompute pixel density at each child centroid. Geometry cuts follow the major covariance axis; subdivision stops at depth 32.

## 3. Covariance-weighted texture cuts

For a texture-triggered split, compute the texture structure tensor $S_R$ in tangent coordinates. Select the covariance eigenvector $u_i$ with the largest score

$$
w_i=\lambda_i\max(0,u_i^T S_R u_i).
$$

Cut through the projected midpoint, perpendicular to the selected axis. Use the major axis when the parent aspect ratio exceeds 4, or when a minor-axis cut would produce a child with aspect ratio above 4 or area below 5% of its parent.

## 4. Gaussian fitting

Fit one Gaussian to each retained leaf region.

- **Position:** world-space centroid.
- **Rotation:** tangent covariance eigenvectors and the source normal.
- **Scale:** tangent standard deviations $\sigma_i=0.65\sqrt{12\lambda_i}$, with normal scale $10^{-7}\sigma_{\min}$ (2% of the minor scale for nearly degenerate regions).
- **Opacity:** 0.99.
- **Color:** area-averaged, filtered linear RGB, converted to sRGB for SH0 encoding.

Save the Gaussian PLY and source-triangle correspondence, including barycentric coordinates, evaluated triangle geometry and UVs.

## 5. PBR-to-SH relighting

Store linear base color $c$, metallic $m$, roughness and shading normal. Four shared GGX transfer matrices $T_1,\ldots,T_4$, indexed by roughness, map incident SH coefficients $a$ to outgoing coefficients $s$:

$$
s=D(R)\big[(1-m)cT_1+(1-m)T_2+mT_3+mcT_4\big]D(R)^T a,
$$

Here $D(R)$ rotates SH coefficients into the world frame. Updating $a$ recomputes appearance in linear RGB. See [PBR-to-SH transfer](pbr-sh-transfer.md) for commands and file formats.

## Implementation

CPU and CUDA use the same algorithm. CUDA keeps subdivision and texture queries in GPU memory. See [the configuration](../configs/texmesh2gs_local_observation_v1.json) for all parameters.
