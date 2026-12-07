# Mesh2Gaussian v1 algorithm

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

When the extent constraint forces subdivision, the primary cut is perpendicular to the major covariance axis at the midpoint of the projected interval. For texture-driven subdivision, the candidate cut normals come from eigenvectors of the texture structure tensor in tangent coordinates and the major covariance axis. Each direction is tested at 35%, 50% and 65% of the projected interval. The selected cut minimizes the sum of the child errors. The minimum child-area fraction is 0.05.

Polygon moments are evaluated in the tangent plane. Texture statistics use a sum pyramid of RGB, squared RGB norm, and the three unique entries of the image-gradient structure tensor. The query uses clipped UV regions, repeat wrapping and level-zero texel-area integration; coarser levels use the fixed subrow quadrature rule. If the RGB variance upper bound already certifies that a region meets all stopping criteria, seven-point quadrature supplies its mean color.

## Gaussian fitting

Each final region produces one Gaussian. Its position is the world-space centroid of the region. The tangent eigenvectors of $C_R$ and the source normal form its rotation frame. The tangent scales are

```text
sigma_i = 0.65 * sqrt(12) * sqrt(lambda_i).
```

The normal scale is $10^{-7}$ times the smaller tangent scale. If the minor tangent scale is below $10^{-6}$ world units or $10^{-4}$ times the major scale, the normal scale is set to 2% of the minor scale. The fixed opacity is 0.99. Mean linear RGB is converted to sRGB, then encoded into the SH0 DC coefficients.

The source triangle index and the first two barycentric coordinates of the centroid are written with every Gaussian. The source geometry and UV metadata retain every nondegenerate evaluated triangle, including unsampled triangles, and record the original loop-triangle indices.

The complete fixed parameter set is in [the v1 configuration](../configs/mesh2gaussian_texture_partition_v1.json).
