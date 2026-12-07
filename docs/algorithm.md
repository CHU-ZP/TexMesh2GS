# TexMesh2GS algorithm

TexMesh2GS fits one Gaussian to each region after subdividing the input triangles. It uses each region's covariance to measure how far the region extends along its two main directions.

Inspired by [Mesh2Gaussian](https://github.com/hwanhuh/mesh2gaussian/tree/45f867e020de892fc563c42e9169b231bfd43154) and [Mesh2Splat](https://github.com/electronicarts/mesh2splat/tree/4f9e4bf9b47bbdf9aadd93c7d0f374de9f8ef5f0).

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
