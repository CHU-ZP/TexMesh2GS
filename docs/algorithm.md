# TexMesh2GS algorithm

TexMesh2GS fits one Gaussian to each region after subdividing the input triangles. It uses each region's covariance to measure how far the region extends along its two main directions.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian/tree/45f867e020de892fc563c42e9169b231bfd43154) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat/tree/4f9e4bf9b47bbdf9aadd93c7d0f374de9f8ef5f0).

## v1.1 Exact: world-space normalization

Let $L_s$ be the diagonal length of the scene's world-space bounding box and $L_m$ the diagonal length of the bounding box of a single mesh object, including its material groups. The mixed reference squared scale is $D^2=L_s L_m$, corresponding to normalization parameter $\alpha=0.5$.

## Triangle retention

The initializer computes the world-space triangle area $A$. With threshold $\tau_f=3\times10^{-6}$, the retention probability is

```text
p = min(1, A / (tau_f * L_s * L_m)).
```

The random draw is derived from the original triangle index and a fixed seed (0), so sampling is independent of chunking. Retained small triangles use their original fitted scale. Every retained triangle begins with one convex region.

## Adaptive regions

A region has area $A_R$, centroid $\mu_R$, and central covariance $C_R$ in its triangle's tangent plane. Let $v_R$ be the mean variance of its three linear RGB channels. The dimensionless error is

```text
E(R) = (A_R / L_s^2) * (trace(C_R) / L_s^2 + v_R).
```

The region is subdivided if its error exceeds $10^{-5}$, its area exceeds $10^{-4} L_s^2$, or its equivalent major-axis squared extent $12\lambda_{\max}(C_R)$ exceeds $10^{-4} L_s L_m$.

When the extent constraint forces subdivision, the cut is perpendicular to the major covariance axis at the midpoint of the projected interval. The initializer also measures the mean channel variance $v_d$ of the sRGB texture. If both $A_R$ and $12\lambda_{\max}(C_R)$ exceed $10^{-5}L_sL_m$, the local texture criterion triggers subdivision when $\sqrt{v_d}>8/255$.

## Covariance-weighted texture cuts

Let $u_i$ and $\lambda_i$ be the eigenvectors and eigenvalues of $C_R$. The display-space texture structure tensor $S_R$ measures image-gradient energy in tangent-plane coordinates. For subdivision triggered by the local texture criterion, the initializer selects the cut normal $u_i$ with the largest score

$$
w_i=\lambda_i\max(0,u_i^T S_R u_i).
$$

The score estimates how much each geometric direction contributes to color variation across the region. The cut passes through the midpoint of the projected interval. If the region has a covariance-based aspect ratio above 4, the initializer uses the major covariance axis as the cut normal. A candidate with the minor axis as its normal is replaced by a cut normal to the major axis if either child would have an aspect ratio above 4 or if the cut would leave a child with less than 5% of the parent area.

When the original error criterion triggers a split without the local texture criterion, the initializer retains the candidate search over texture structure eigenvectors and the major covariance axis at 35%, 50% and 65% of the projected interval. It selects the cut that minimizes the sum of the child errors.

Polygon moments are evaluated in the tangent plane. Texture statistics use a sum pyramid of RGB, squared RGB norm, and the three unique entries of the image-gradient structure tensor. The query uses clipped UV regions, repeat wrapping and level-zero texel-area integration; coarser levels use the fixed subrow quadrature rule. If the RGB variance upper bound certifies that a region meets the original error and geometry limits, seven-point quadrature can supply its mean color once the local texture criterion is also satisfied. CUDA batches polygon subdivision, texture statistics and Gaussian fitting. Numerically ambiguous decisions near the subdivision thresholds are recomputed with the CPU reference, including the complete source-triangle recursion when needed.

## Gaussian fitting

Each final region produces one Gaussian. Its position is the world-space centroid of the region. The tangent eigenvectors of $C_R$ and the source normal form its rotation frame. The tangent scales are

```text
sigma_i = 0.65 * sqrt(12) * sqrt(lambda_i).
```

The factor 0.65 comes from the raster-space scale in [Mesh2Splat](https://github.com/electronicarts/mesh2splat/blob/4f9e4bf9b47bbdf9aadd93c7d0f374de9f8ef5f0/README.md#method), which sets the Gaussian standard deviation to about 0.65 times the width of a pixel. For a square of width $h$, the covariance eigenvalues are both $h^2/12$, so the formula gives a standard deviation of $0.65h$ along each axis. TexMesh2GS applies the same multiplier to the measured covariance of each region.

The normal scale is $10^{-7}$ times the smaller tangent scale. If the minor tangent scale is below $10^{-6}$ world units or $10^{-4}$ times the major scale, the normal scale is set to 2% of the minor scale. The fixed opacity is 0.99. Mean linear RGB is converted to sRGB, then encoded into the SH0 DC coefficients.

The source triangle index and the first two barycentric coordinates of the centroid are written with every Gaussian. The source geometry and UV metadata retain every nondegenerate evaluated triangle, including unsampled triangles, and record the original loop-triangle indices.

The complete fixed parameter set is in [the covariance configuration](../configs/texmesh2gs_covariance_exact_v1.json).


## v1.2: local observation distance

The local-observation method uses a field $d_0(x)$ estimated from the mesh itself. It needs no scene bounding-box normalization or camera poses.

For each mesh object, a local support length is estimated from its bounding box and up to 24 nearby object bounds. The method selects 24–192 deterministic area-weighted surface anchors per object. It casts 30 rays in the two normal hemispheres at each anchor and measures the largest finite interval between intersections, tracing up to six hits per ray. Substantial intervals provide samples of the surrounding free space. If at least 40% of directions have substantial intervals, the estimated distance is their 75th percentile. Otherwise, the distance is twice the local support length. Bounds based on local support and context prevent extremely short or long estimates. The algorithm interpolates anchor log distances using the four nearest anchors on the same object.

Set `q = detail`, the reference image width $W = 1280$, and horizontal field of view $\theta=70^\circ$ by default. The representative pixel density is

$$
d(x)=d_0(x)/q, \qquad
f=\frac{W}{2\tan(\theta/2)}, \qquad
\rho(x)=\frac{f}{d(x)}.
$$

A uniform rescaling of the mesh scales both its geometric lengths and its estimated distances by the same factor. Projected lengths and approximate projected areas therefore remain unchanged apart from numerical differences. The estimate uses the input mesh-object grouping, so changing that grouping can affect the distance field.

For a source triangle of area $A$, its retention probability is

$$
p=\min(1,\,0.5 A\rho^2).
$$

The representative projected area includes a factor of 0.5 for viewing angle. Sampling uses the same deterministic triangle-index draw as v1.1. At a region's centroid, the projected three-standard-deviation major-axis radius is $r=3\sigma_{\max}\rho$. A region is split along its major covariance axis if $r>32$ pixels.

The texture pyramid is filtered per source triangle. Let $J$ map tangent-plane coordinates to texture texels. An isotropic mip level is selected using $\lfloor\log_2(\max(1,\|J\|_2/\rho))\rfloor$, clamped to available levels. Mip levels use box averaging in linear RGB. When a region satisfies the geometry limit, texture subdivision uses the covariance-weighted direction rule above if all of these conditions hold:

- $r>4$ pixels;
- $A_R\rho^2>4$ square pixels;
- its UV span exceeds one texel of the selected mip level;
- the display-space texture RMS exceeds $8/255$.

The center-dependent density is re-evaluated for child regions. The final Gaussian fitting and source-triangle correspondence follow the same procedure as v1.1. No global Gaussian count cap is imposed.

The CUDA implementation uses Warp for ray queries and the existing native CUDA kernels for polygon refinement, texture integration and Gaussian packing. Local numerical exceptions use CPU polygon operations and texture queries. The complete local-observation backend currently requires CUDA; v1.1 Exact remains available independently on CPU and CUDA.

The fixed settings are in [the local-observation configuration](../configs/texmesh2gs_local_observation_v1.json).
