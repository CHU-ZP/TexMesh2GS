"""Forward metallic-roughness PBR -> real SH transport (linear radiance).

The BRDF is the Fresnel-weighted dielectric / metal mixture in glTF 2.0
Appendix B. The reusable canonical-normal operator is integrated once.
No view/BRDF samples are evaluated during per-Gaussian relighting.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np

SCHEMA = "texmesh2gs.pbr-sh-transfer.v1"
SH_C0 = 1 / math.sqrt(4 * math.pi)
GLTF_F0 = .04
MIN_ROUGHNESS = .02  # avoid the zero-width delta distribution
MAX_DEGREE = 3


def _degree(degree):
    if not isinstance(degree, (int, np.integer)) or not 0 <= degree <= MAX_DEGREE:
        raise ValueError(f"SH degree must be an integer in [0, {MAX_DEGREE}]")
    return int(degree)


def _stack(values, xp, axis=-1):
    return np.stack(values, axis=axis) if xp is np else xp.stack(values, dim=axis)


def sh_band(directions, l, xp=np):
    """Real orthonormal SH, order m=-l..l, same signs as 3DGS."""
    x, y, z = (directions[..., i] for i in range(3))
    if l == 0:
        return (x*0 + SH_C0)[..., None]
    if l == 1:
        k = .4886025119029199
        return _stack((-k*y, k*z, -k*x), xp)
    xx, yy, zz = x*x, y*y, z*z
    if l == 2:
        k = 1.0925484305920792
        return _stack((k*x*y, -k*y*z, .31539156525252005*(2*zz-xx-yy),
                       -k*x*z, .5462742152960396*(xx-yy)), xp)
    if l == 3:
        return _stack((-.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
                       -.4570457994644658*y*(4*zz-xx-yy),
                       .3731763325901154*z*(2*zz-3*xx-3*yy),
                       -.4570457994644658*x*(4*zz-xx-yy),
                       1.445305721320277*z*(xx-yy),
                       -.5900435899266435*x*(xx-3*yy)), xp)
    raise ValueError("Unsupported SH band")


def sh_basis(directions, degree=3):
    d = np.asarray(directions)
    if d.shape[-1] != 3:
        raise ValueError("Directions must have three coordinates")
    return np.concatenate([sh_band(d, l) for l in range(_degree(degree)+1)], axis=-1)


def _ring(z, azimuth):
    phi = np.asarray(azimuth)
    z = np.asarray(z)
    radius = np.sqrt(np.maximum(0, 1-z*z))
    x, y, z = np.broadcast_arrays(radius*np.cos(phi), radius*np.sin(phi), z)
    return np.stack((x, y, z), axis=-1)


@lru_cache(maxsize=None)
def _rotation_nodes(l):
    """Exact change of basis on a single degree-l harmonic subspace.

    At a fixed latitude, the 2l+1 Fourier modes are linearly independent.
    Choose a well-conditioned latitude. This evaluates basis polynomials,
    not PBR radiance, and introduces no angular approximation.
    """
    phis = 2*np.pi*np.arange(2*l+1)/(2*l+1)
    best = None
    for z in np.linspace(.05, .95, 91):
        d = _ring(z, phis)
        y = sh_band(d, l)
        condition = np.linalg.cond(y)
        if best is None or condition < best[0]:
            best = condition, d, y
    return best[1], np.linalg.inv(best[2])


def normal_frames(normal, xp=np):
    """Orthonormal local-to-world frame with +z along the shading normal."""
    x, y, z = (normal[..., i] for i in range(3))
    sign = xp.where(z >= 0, z*0+1, z*0-1)
    a = -1/(sign+z)
    b = x*y*a
    t = _stack((1+sign*x*x*a, sign*b, -sign*x), xp)
    bit = _stack((b, sign+y*y*a, -y), xp)
    return _stack((t, bit, normal), xp)


def _array(value, like, xp):
    return np.asarray(value, dtype=like.dtype) if xp is np else xp.as_tensor(value, dtype=like.dtype, device=like.device)


def rotate_coefficients(coefficients, coordinate_map, degree, xp=np):
    """Coefficients of f(R d), where coordinate_map=R.

    The polynomial rotation is exact independently for every SH degree.
    """
    result = []
    for l in range(_degree(degree)+1):
        band = coefficients[:, l*l:(l+1)**2, :]
        if l == 0:
            result.append(band)
            continue
        nodes, inverse = _rotation_nodes(l)
        dirs = xp.einsum("nij,kj->nki", coordinate_map, _array(nodes, coefficients, xp))
        values = xp.einsum("nkj,njc->nkc", sh_band(dirs, l, xp), band)
        result.append(xp.einsum("ik,nkc->nic", _array(inverse, coefficients, xp), values))
    return np.concatenate(result, axis=1) if xp is np else xp.cat(result, dim=1)


def _gauss01(n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return (nodes+1)/2, weights/2


def hemisphere_quadrature(n_z, n_phi):
    z, w = _gauss01(n_z)
    phi = (np.arange(n_phi)+.5)*2*np.pi/n_phi
    return (_ring(z[:, None], phi[None, :]).reshape(-1, 3),
            np.broadcast_to(w[:, None]*2*np.pi/n_phi, (n_z, n_phi)).reshape(-1))


def _schlick(voh):
    return (1-np.clip(voh, 0, 1))**5


def _smith_g2(nov, nol, alpha):
    a2 = alpha*alpha
    return 2*nov*nol / (nol*np.sqrt(a2+(1-a2)*nov*nov) +
                        nov*np.sqrt(a2+(1-a2)*nol*nol))


def _diffuse_meridian(view, incoming, weight, y_in):
    h = incoming+view
    voh = (h@view)/np.linalg.norm(h, axis=1)
    fresnel = GLTF_F0+(1-GLTF_F0)*_schlick(voh)
    return ((1-fresnel)*incoming[:, 2]*weight/np.pi)@y_in


def _specular_meridian(view, half, weight, roughness, degree):
    """Change variables from incoming directions to GGX half vectors.

    The deterministic quadrature integrates against D(h)*cos(theta_h).
    The Jacobian cancels D and the half-vector PDF, making narrow lobes
    at low roughness tractable without a dense incident-direction grid.
    """
    voh = half@view
    incoming = 2*voh[:, None]*half-view
    mask = (voh > 0) & (incoming[:, 2] > 0)
    if not mask.any():
        return np.zeros((3, (degree+1)**2), dtype=np.float64)
    v = voh[mask]
    h = half[mask]
    li = incoming[mask]
    nov, nol = view[2], li[:, 2]
    g = _smith_g2(nov, nol, max(MIN_ROUGHNESS, roughness)**2)
    w = weight[mask]*g*v/(nov*h[:, 2])
    schlick = _schlick(v)
    fd = GLTF_F0+(1-GLTF_F0)*schlick
    weights = np.stack((w*fd, w*schlick, w*(1-schlick)), axis=0)
    return weights@sh_basis(li, degree)


def _half_quadrature(roughness, n_z, n_phi):
    u, w = _gauss01(n_z)
    alpha = max(MIN_ROUGHNESS, roughness)**2
    z = np.sqrt((1-u)/(1+(alpha*alpha-1)*u))
    phi = (np.arange(n_phi)+.5)*2*np.pi/n_phi
    return (_ring(z[:, None], phi[None, :]).reshape(-1, 3),
            np.broadcast_to(w[:, None]/n_phi, (n_z, n_phi)).reshape(-1))


def _azimuth_rotate(response, phi, degree):
    result = np.broadcast_to(response[:, None, :], (len(response), len(phi), response.shape[-1])).copy()
    for l in range(degree+1):
        center = l*l+l
        for m in range(1, l+1):
            s, c = np.sin(m*phi), np.cos(m*phi)
            neg, pos = response[:, center-m, None], response[:, center+m, None]
            result[:, :, center-m] = neg*c+pos*s
            result[:, :, center+m] = pos*c-neg*s
    return result


def _parity_z(degree):
    return np.array([(-1)**(l+abs(m)) for l in range(degree+1) for m in range(-l,l+1)])


def _project_meridian(responses, z, weights, degree_in, degree_out, backface, back_weight=.02):
    # Rotational symmetry about +z: only a single outgoing meridian needs
    # expensive BRDF quadrature. Azimuth integration is exact for SH products.
    phi = 2*np.pi*np.arange(2*(degree_in+degree_out)+1)/(2*(degree_in+degree_out)+1)
    yout = sh_basis(_ring(z[:, None], phi[None, :]), degree_out)
    total = np.zeros((responses.shape[1], (degree_out+1)**2, (degree_in+1)**2))
    for i in range(len(z)):
        rotated = _azimuth_rotate(responses[i], phi, degree_in)
        total += weights[i]*2*np.pi/len(phi)*np.einsum("pq,kpi->kqi", yout[i], rotated)
    # Extend the front-side angular function to a whole sphere for the SH
    # orthogonal projection. Mirror-front does not introduce a dark backside.
    pout = _parity_z(degree_out)[None, :, None]
    if backface == "mirror-front":
        return total*(1+pout)
    if backface == "two-sided":
        return total*(1+pout*_parity_z(degree_in)[None, None, :])
    if backface == "front-weighted":
        if not 0 < back_weight <= 1:
            raise ValueError("Back hemisphere weight must be in (0,1]")
        # Weighted projection: emphasize the physical front hemisphere,
        # with a weak mirrored backside term controlling extrapolation.
        gram = np.einsum("zpq,zpk,z->qk",yout,yout,weights)*2*np.pi/len(phi)
        parity = _parity_z(degree_out)
        gram += back_weight*gram*parity[:,None]*parity[None,:]
        rhs = total*(1+back_weight*pout)
        return np.linalg.solve(gram,rhs)
    raise ValueError("Invalid backface projection")


@dataclass
class TransferTable:
    roughness: np.ndarray
    matrices: np.ndarray
    degree_in: int
    degree_out: int
    backface: str
    quadrature: dict

    def validate(self):
        di, do = _degree(self.degree_in), _degree(self.degree_out)
        expected = (len(self.roughness), 4, (do+1)**2, (di+1)**2)
        if (len(self.roughness) < 2 or self.roughness[0] != 0 or self.roughness[-1] != 1 or
                not np.all(np.diff(self.roughness)>0) or self.matrices.shape != expected or
                not np.isfinite(self.matrices).all()):
            raise ValueError("Invalid transfer table")
        if self.backface not in ("mirror-front", "two-sided", "front-weighted"):
            raise ValueError("Invalid backface policy")
        if self.backface == "front-weighted" and not 0 < self.quadrature.get("back_weight", 0) <= 1:
            raise ValueError("Invalid back hemisphere weight")
        return self

    def save(self, path):
        self.validate()
        info = dict(schema=SCHEMA, degree_in=self.degree_in, degree_out=self.degree_out,
                    backface=self.backface, quadrature=self.quadrature, roughness_floor=MIN_ROUGHNESS,
                    brdf="glTF Appendix B dielectric/metal mixture, GGX Smith correlated",
                    color_space="linear", basis="3DGS real SH, outgoing surface-to-camera direction")
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, roughness=self.roughness, matrices=self.matrices,
                                info=json.dumps(info, sort_keys=True))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["info"]))
            if info["schema"] != SCHEMA or info["roughness_floor"] != MIN_ROUGHNESS:
                raise ValueError("Unsupported PBR transfer table version")
            return cls(data["roughness"], data["matrices"], info["degree_in"], info["degree_out"],
                       info["backface"], info["quadrature"]).validate()


def build_table(degree_in=3, degree_out=3, roughness_steps=65,
                outgoing_z=48, incoming_z=64, incoming_phi=128,
                backface="front-weighted", back_weight=.02):
    """Deterministically integrate four reusable BRDF basis operators."""
    di, do = _degree(degree_in), _degree(degree_out)
    if min(roughness_steps, outgoing_z, incoming_z, incoming_phi) < 2:
        raise ValueError("At least two samples per quadrature axis")
    rz = np.linspace(0, 1, roughness_steps)
    z, w = _gauss01(outgoing_z)
    views = _ring(z, 0.)
    incident, iw = hemisphere_quadrature(incoming_z, incoming_phi)
    yin = sh_basis(incident, di)
    diffuse = np.stack([_diffuse_meridian(v, incident, iw, yin) for v in views])[:, None, :]
    td = _project_meridian(diffuse, z, w, di, do, backface, back_weight)[0]
    mats = np.empty((len(rz), 4, (do+1)**2, (di+1)**2))
    for k, rough in enumerate(rz):
        half, hw = _half_quadrature(rough, incoming_z, incoming_phi)
        resp = np.stack([_specular_meridian(v, half, hw, rough, di) for v in views])
        mats[k, 0] = td
        mats[k, 1:] = _project_meridian(resp, z, w, di, do, backface, back_weight)
    return TransferTable(rz, mats, di, do, backface,
                         dict(outgoing_z=outgoing_z, incoming_z=incoming_z, incoming_phi=incoming_phi,
                              back_weight=back_weight if backface=="front-weighted" else None)).validate()


def _transfer_backend(device):
    if device == "cpu":
        return np, None
    if device != "cuda":
        raise ValueError("Transfer device must be cpu or cuda")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA SH transfer requires CUDA-enabled PyTorch")
    return torch, torch.device("cuda")


class TransferEvaluator:
    """Reusable table and light, ready for bounded CPU/CUDA batches."""

    def __init__(self, table, light, device="cpu"):
        self.table = table.validate()
        if light is not None:
            light = np.asarray(light, dtype=np.float64)
            if light.shape != ((table.degree_in+1)**2, 3) or not np.isfinite(light).all():
                raise ValueError("Light must contain finite linear RGB SH coefficients")
        self.xp, self.device = _transfer_backend(device)
        self.light = self.array(light) if light is not None else None
        self.matrices = self.array(table.matrices)
        self.roughness = self.array(table.roughness)

    def array(self, value):
        if self.xp is np:
            return np.asarray(value, dtype=np.float64)
        return self.xp.as_tensor(np.array(value, copy=True), dtype=self.xp.float64, device=self.device)

    def __call__(self, colors, metallic, roughness, normals, *, incident=None):
        xp, table = self.xp, self.table
        colors, metallic, roughness, normals = (self.array(x) for x in (colors, metallic, roughness, normals))
        n = len(colors)
        if colors.shape != (n, 3) or normals.shape != (n, 3) or metallic.shape != (n,) or roughness.shape != (n,):
            raise ValueError("Invalid PBR rows")
        for x in (colors, metallic, roughness, normals):
            if not bool(xp.isfinite(x).all()):
                raise ValueError("Nonfinite PBR attribute")
        if bool((colors < 0).any()) or bool((colors > 1).any()) or bool((metallic < 0).any()) or bool((metallic > 1).any()) or bool((roughness < 0).any()) or bool((roughness > 1).any()):
            raise ValueError("PBR attributes outside [0,1]")
        length = (normals*normals).sum(-1)**.5
        if bool((length < 1e-12).any()):
            raise ValueError("Zero shading normal")
        frames = normal_frames(normals/length[:, None], xp)
        if incident is not None:
            incoming = self.array(incident)
            if incoming.shape != (n, (table.degree_in+1)**2, 3) or not bool(xp.isfinite(incoming).all()):
                raise ValueError("Local incident light must have shape (N,K,3) and be finite")
        elif self.light is not None:
            incoming = np.broadcast_to(self.light, (n, *self.light.shape)) if xp is np else self.light.expand(n, -1, -1)
        else:
            raise ValueError("No incident light was supplied")
        local = rotate_coefficients(incoming, frames, table.degree_in, xp)
        if xp is np:
            lo = np.clip(np.searchsorted(self.roughness, roughness, side="right")-1, 0, len(table.roughness)-2)
        else:
            lo = xp.clamp(xp.searchsorted(self.roughness, roughness.contiguous(), right=True)-1, 0, len(table.roughness)-2)
        f = ((roughness-self.roughness[lo])/(self.roughness[lo+1]-self.roughness[lo]))[:, None, None, None]
        # Bound the temporary arrays by caller's chunk size. Linear material
        # weights and interpolation avoid material-specific LUTs.
        matrix = self.matrices[lo]*(1-f)+self.matrices[lo+1]*f
        m = metallic[:, None]
        weights = _stack(((1-m)*colors, (1-m)+colors*0, m+colors*0, m*colors), xp, axis=1)
        result = (np.einsum("nkoi,nic,nkc->noc", matrix, local, weights, optimize=True)
                  if xp is np else xp.einsum("nkoi,nic,nkc->noc", matrix, local, weights))
        inverse = frames.swapaxes(1, 2)
        out = rotate_coefficients(result, inverse, table.degree_out, xp)
        return out if xp is np else out.cpu().numpy()


def project_environment(image, degree=3):
    """Project a linear RGB equirectangular environment (north +z, phi +x).

    Pixel solid angle is integrated exactly in colatitude, directions use
    pixel centres. This is a once-per-environment operation.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() or (image < 0).any():
        raise ValueError("Environment must be a nonnegative finite HxWx3 linear RGB image")
    h, w, _ = image.shape
    theta = np.pi*(np.arange(h)+.5)/h
    phi = 2*np.pi*(np.arange(w)+.5)/w
    dz = np.cos(np.pi*np.arange(h)/h)-np.cos(np.pi*(np.arange(h)+1)/h)
    result = np.zeros(((_degree(degree)+1)**2, 3))
    for i in range(h):
        result += (sh_basis(_ring(np.cos(theta[i]), phi), degree).T@image[i])*dz[i]*2*np.pi/w
    return result


def load_light(path, degree):
    path = Path(path)
    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=False)
        return project_environment(data, degree) if data.ndim == 3 else data
    value = json.loads(path.read_text())
    if value["color_space"] != "linear" or value["degree"] != degree:
        raise ValueError("Light degree or color space differs from transfer table")
    return np.asarray(value["coefficients"], np.float64)


def save_light(path, light, degree):
    light = np.asarray(light)
    if light.shape != ((_degree(degree)+1)**2, 3) or not np.isfinite(light).all():
        raise ValueError("Invalid light")
    Path(path).write_text(json.dumps(dict(degree=degree, color_space="linear", coefficients=light.tolist()), indent=2)+"\n")
