# TexMesh2GS algorithm

TexMesh2GS converts textured meshes into Gaussian primitives by adaptively subdividing triangles. Each final region produces one Gaussian. The initializer estimates the typical distance from which a surface is observed using the mesh itself, so it needs neither camera poses nor a global point budget.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian/tree/45f867e020de892fc563c42e9169b231bfd43154) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat/tree/4f9e4bf9b47bbdf9aadd93c7d0f374de9f8ef5f0).

## Local observation distance

For each mesh object, a local support length is estimated from its bounding box and up to 24 nearby object bounds. The initializer selects 24–192 deterministic, area-weighted surface anchors per object. It casts 30 rays in the two normal hemispheres at each anchor and measures the largest finite interval between intersections, tracing up to six hits per ray.

If at least 40% of directions have substantial intervals, the observation distance is their 75th percentile. Otherwise, it is twice the local support length. Local support and context bound the estimate. The initializer interpolates log distances from the four nearest anchors on the same object to obtain a distance field $d_0(x)$.

With detail parameter $q$, reference width $W=1280$ and horizontal field of view $\theta=70^\circ$, the representative pixel density is

$$
d(x)=d_0(x)/q,\qquad
f=\frac{W}{2\tan(\theta/2)},\qquad
\rho(x)=\frac{f}{d(x)}.
$$

Uniformly rescaling the mesh scales geometric lengths and observation distances by the same factor, preserving projected lengths and approximate projected areas up to numerical differences. The distance field uses the input mesh-object grouping.

## Triangle sampling and adaptive subdivision

A source triangle of area $A$ is retained with probability

$$
p=\min(1,\,0.5 A\rho^2).
$$

The factor 0.5 approximates viewing angle. A deterministic draw based on the source triangle index makes sampling independent of chunking. Each retained triangle begins with one convex region.

Let $A_R$, $\mu_R$ and $C_R$ denote its area, centroid and tangent-plane central covariance. The projected three-standard-deviation major-axis radius is $r=3\sigma_{\max}\rho$. A region splits along its major covariance axis if $r>32$ pixels. Child regions re-evaluate their local observation distance at their centroids.

The texture is filtered per source triangle. If $J$ maps tangent-plane coordinates to texture texels, its isotropic mip level is

$$
\left\lfloor\log_2(\max(1,\|J\|_2/\rho))\right\rfloor,
$$

clamped to available levels. Mip levels use box averaging in linear RGB.

Once the geometry constraint is satisfied, texture subdivision is triggered if all of the following hold:

- $r>4$ pixels;
- $A_R\rho^2>4$ square pixels;
- the region's UV span exceeds one texel of the selected mip level;
- the display-space texture RMS exceeds $8/255$.

## Covariance-weighted texture cuts

Let $u_i$ and $\lambda_i$ be eigenvectors and eigenvalues of $C_R$. The display-space texture structure tensor $S_R$ measures the image-gradient energy in tangent-plane coordinates. For a texture-triggered split, the cut normal is the covariance eigenvector with the largest score

$$
w_i=\lambda_i\max(0,u_i^T S_R u_i).
$$

The cut passes through the midpoint of the projected interval. If the region's covariance-based aspect ratio exceeds 4, the initializer uses the major covariance axis. A candidate minor-axis cut is replaced by the major-axis cut if either child would have an aspect ratio above 4 or less than 5% of the parent area.

The texture sum pyramid stores RGB, squared RGB norm and gradient structure statistics. Queries use clipped UV regions, repeat wrapping, level-zero texel-area integration and fixed coarser-level subrow quadrature. Final Gaussian colors use seven-point quadrature on the selected mip level.

## Gaussian fitting

The Gaussian position is the world-space centroid. The tangent covariance eigenvectors and source normal form its rotation frame. The tangent scales are

$$
\sigma_i=0.65\sqrt{12}\sqrt{\lambda_i}.
$$

The 0.65 factor is inspired by the raster-space scale in Mesh2Splat. The normal scale is $10^{-7}$ times the smaller tangent scale. If that tangent scale lies below $10^{-6}$ world units or below $10^{-4}$ times the major scale, the normal scale is 2% of the minor scale. Opacity is fixed at 0.99. Mean linear RGB is converted to sRGB and encoded in the SH0 coefficients.

The output retains the source triangle index and two barycentric coordinates per Gaussian, together with evaluated source geometry, UVs and original loop-triangle indices. There is no global Gaussian count cap.

## CPU and CUDA backends

Both backends use the same local-observation algorithm and parameters. Warp executes BVH ray queries on the selected device. The C++17 CPU and CUDA libraries share per-index kernels for polygon cuts, texture pyramids, texture integration and Gaussian packing; the CPU executes batches in parallel using OpenMP when available. The CPU uses up to eight worker threads by default; set `MESH2GS_CPU_THREADS` to change the count. The CUDA backend keeps the active region frontier and per-triangle data in device memory. Each wave evaluates the same four-nearest-anchor distance interpolation, projected geometry limits and UV span before querying texture statistics and applying the shared covariance-weighted cut. Only compact final leaf parameters and exceptional subtrees are transferred to the host, apart from bounded frontier spill. Near-threshold decisions and ambiguous neighbours use the original reference operations, including the original LAPACK eigenvector selection for exceptional cuts. The image/mip cache retains bounded reusable texture data; a separate color-only pyramid avoids computing statistics that final color sampling does not use. Floating-point differences in ray intersections can change individual distance estimates or split decisions.

The fixed settings are in [the configuration](../configs/texmesh2gs_local_observation_v1.json).
