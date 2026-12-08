# TexMesh2GS algorithm

TexMesh2GS converts textured meshes into 3D Gaussians by adaptive triangle subdivision. Each final surface region produces one Gaussian. The method requires neither input cameras nor a global point budget.

## 1. Local observation distance

Estimate a local support length from each object's bounding box and nearby objects. Sample surface anchors and cast rays in both normal hemispheres to measure free-space intervals. Use the 75th percentile of substantial intervals when at least 40% of ray directions provide them. For open surfaces, use twice the local support length. Bound the estimate using local support and context, then interpolate log distances from the four nearest anchors within the same object to obtain the observation distance $d_0(x)$.

For detail parameter $q$, reference width $W=1280$ and horizontal field of view $\theta=70^\circ$, define the projected pixel density

$$
\rho(x)=\frac{qW}{2d_0(x)\tan(\theta/2)}.
$$

Increasing $q$ increases the sampling resolution. Uniformly scaling the mesh also scales $d_0$, preserving the projected size of surface regions.

## 2. Adaptive subdivision

Retain a triangle of area $A$ with probability $p=\min(1,0.5A\rho^2)$ using a deterministic draw. Recursively subdivide each retained triangle using convex polygon moments to compute its area $A_R$, centroid and tangent-plane covariance $C_R$.

Let $\lambda_i$ denote the eigenvalues of $C_R$. The projected Gaussian radius is

$$
r=3\rho\,(0.65\sqrt{12\lambda_{\max}}).
$$

For each source triangle, select mip level $\lfloor\log_2(\max(1,\|J\|_2/\rho))\rfloor$, clamped to available levels. Here $J$ maps tangent coordinates to texture texels. The mip pyramid uses box averaging in linear RGB.

| Criterion | Subdivision rule |
| --- | --- |
| Geometry | $r>32$ px |
| Texture | $r>4$ px, $A_R\rho^2>4$ px², UV span > 1 mip texel, and display-space texture RMS > $8/255$ |

Re-evaluate the local pixel density at each child centroid. Geometry-triggered cuts follow the major covariance axis. Subdivision stops at depth 32.

## 3. Covariance-weighted texture cuts

For a texture-triggered split, compute the texture structure tensor $S_R$ in tangent coordinates. Select the covariance eigenvector $u_i$ with the largest score

$$
w_i=\lambda_i\max(0,u_i^T S_R u_i).
$$

Place the cut through the midpoint of the projected interval, perpendicular to the selected eigenvector. Use the major covariance axis when the parent aspect ratio exceeds 4. Replace a minor-axis cut if either child exceeds aspect ratio 4 or has less than 5% of the parent area. Texture statistics come from a mip pyramid integrating RGB, color variance and gradients over UV regions.

## 4. Gaussian fitting

Fit one Gaussian to each retained leaf region.

- **Position:** world-space centroid.
- **Rotation:** tangent covariance eigenvectors and the source normal.
- **Scale:** tangent standard deviations $\sigma_i=0.65\sqrt{12\lambda_i}$, with normal scale $10^{-7}\sigma_{\min}$ (2% of the minor scale for nearly degenerate regions).
- **Opacity:** 0.99.
- **Color:** area-averaged, filtered linear RGB, converted to sRGB for SH0 encoding.

Save the Gaussian PLY and source-triangle correspondence, including barycentric coordinates, evaluated triangle geometry and UVs.

## 5. PBR-to-SH relighting

The PBR extension stores linear base color $c$, metallic $m$, roughness and shading normal independently of illumination. A shared lookup table contains four GGX BRDF transfer matrices $T_1,\ldots,T_4$ indexed by roughness. For each color channel, compute outgoing SH coefficients $s$ from incident SH coefficients $a$:

$$
s=D(R)\big[(1-m)cT_1+(1-m)T_2+mT_3+mcT_4\big]D(R)^T a,
$$

where $D(R)$ rotates the local SH basis to the world frame. The ceiling-light example computes local incident SH3 from area-light solid angles and Mesh shadow rays. Updating the incident light field recomputes Gaussian appearance in scene-linear RGB. See [PBR-to-SH transfer](pbr-sh-transfer.md) for the material model, file format and relighting commands.

## Implementation

CPU and CUDA share the same subdivision and fitting rules. The CUDA backend keeps active regions, observation-distance interpolation and texture queries in device memory. The complete parameters are in [the configuration](../configs/texmesh2gs_local_observation_v1.json).
