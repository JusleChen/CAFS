"""Three-layer HGA assembly in a common, head-centred coordinate frame."""

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sph_harm_y

from .hga import CONDUCTIVITY, hga_leadfields

_DEGREE = 12
_MODES = (_DEGREE + 1) ** 2


def _modes(degree: int) -> list[tuple[int, int]]:
    return [(ell, emm) for ell in range(degree + 1) for emm in range(-ell, ell + 1)]


def _real_component(
    value: np.ndarray, deriv: np.ndarray, emm: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if emm == 0:
        return value.real, deriv[:, 0].real, deriv[:, 1].real
    if emm > 0:
        scale = math.sqrt(2.0)
        return scale * value.real, scale * deriv[:, 0].real, scale * deriv[:, 1].real
    scale = math.sqrt(2.0)
    return scale * value.imag, scale * deriv[:, 0].imag, scale * deriv[:, 1].imag


def _harmonics(theta, phi, degree):
    """Orthonormal real harmonics and angular derivatives in degree-major order."""
    values, dtheta, dphi = [], [], []
    for ell, emm in _modes(degree):
        value, deriv = sph_harm_y(ell, abs(emm), theta, phi, diff_n=1)
        v, dt, dp = _real_component(value, deriv, emm)
        values.append(v)
        dtheta.append(dt)
        dphi.append(dp)
    return np.column_stack(values), np.column_stack(dtheta), np.column_stack(dphi)


def _angles(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    radius = np.linalg.norm(points, axis=1)
    direction = points / np.maximum(radius[:, None], 1e-30)
    theta = np.arccos(np.clip(direction[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(direction[:, 1], direction[:, 0]), 2.0 * np.pi)
    return radius, theta, phi


def _quadrature():
    """Gauss-Legendre nodes in cos(theta) with uniform longitude."""
    n_theta, n_phi = 4 * _DEGREE + 16, 8 * _DEGREE + 32
    u, wu = leggauss(int(n_theta))
    phi_1d = np.arange(int(n_phi), dtype=float) * (2.0 * np.pi / int(n_phi))
    uu, pp = np.meshgrid(u, phi_1d, indexing="ij")
    theta = np.arccos(np.clip(uu.ravel(), -1.0, 1.0))
    phi = pp.ravel()
    weights = np.repeat(wu, int(n_phi)) * (2.0 * np.pi / int(n_phi))
    sin_theta = np.sin(theta)
    er = np.column_stack(
        (sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta))
    )
    et = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -sin_theta)
    )
    ep = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    return {
        "theta": theta,
        "phi": phi,
        "weights": weights,
        "er": er,
        "et": et,
        "ep": ep,
        "sin_theta": sin_theta,
    }


def _solid_basis(
    points_u: np.ndarray, degree: int, decaying: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return dimensionless solid-harmonic values and Cartesian gradients."""
    points_u = np.asarray(points_u, dtype=float)
    radius, theta, phi = _angles(points_u)
    if np.any(radius <= 1e-12):
        raise ValueError("solid harmonics cannot be evaluated at the origin")
    Y, dtheta, dphi = _harmonics(theta, phi, degree)

    er = points_u / radius[:, None]
    st = np.sin(theta)
    et = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -st)
    )
    ep = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    values = np.empty_like(Y)
    gradients = np.empty((len(points_u), Y.shape[1], 3), dtype=float)
    for j, (ell, _) in enumerate(_modes(degree)):
        exponent = -(ell + 1) if decaying else ell
        radial_power = np.power(radius, exponent)
        gradient_factor = np.power(radius, exponent - 1)
        values[:, j] = radial_power * Y[:, j]
        gradients[:, j, :] = gradient_factor[:, None] * (
            exponent * Y[:, j, None] * er
            + dtheta[:, j, None] * et
            + (dphi[:, j] / np.maximum(st, 1e-12))[:, None] * ep
        )
    return values, gradients


def _projection(
    test_basis: np.ndarray, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    return test_basis.T @ (weights[:, None] * values)


def _boundary(coefficients, quad, harmonics):
    """Evaluate the log-radius graph and outward normal on the common grid."""
    Y, dtheta, dphi = harmonics
    r = np.exp(Y @ coefficients)
    rt, rp = r * (dtheta @ coefficients), r * (dphi @ coefficients)
    er, et, ep = quad["er"], quad["et"], quad["ep"]
    sin_theta = quad["sin_theta"]
    xt = rt[:, None] * er + r[:, None] * et
    xp = rp[:, None] * er + r[:, None] * sin_theta[:, None] * ep
    cross = np.cross(xt, xp)
    jacobian = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(jacobian[:, None], 1e-30)
    outward = np.sum(normal * er, axis=1) < 0
    normal[outward] *= -1.0
    if not np.isfinite(jacobian).all() or np.any(jacobian <= 0):
        raise ValueError("invalid HGA interface")
    points = r[:, None] * er
    regular, grad = _solid_basis(points, _DEGREE, False)
    normal_regular = np.einsum("qni,qi->qn", grad, normal)
    del grad
    decaying, grad = _solid_basis(points, _DEGREE, True)
    return {
        "radius": r,
        "points_u": points,
        "normal": normal,
        "test_basis": Y,
        "integration_weights": quad["weights"],
        "graph_jacobian_u": jacobian / np.maximum(sin_theta, 1e-12),
        "regular": regular,
        "regular_normal": normal_regular,
        "decaying": decaying,
        "decaying_normal": np.einsum("qni,qi->qn", grad, normal),
    }


def _source_frames(
    source_relative_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    radius, theta, phi = _angles(np.asarray(source_relative_m, dtype=float))
    st = np.sin(theta)
    er = np.asarray(source_relative_m, dtype=float) / np.maximum(
        radius[:, None], 1e-300
    )
    et = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -st)
    )
    ep = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    return radius, theta, phi, er, np.stack((et, ep), axis=1)


def _source_coefficients(source_relative_m, radius_scale_m):
    """Real harmonic coefficients for the three Cartesian dipole orientations."""
    sigma = CONDUCTIVITY[0]
    source_u = source_relative_m / float(radius_scale_m)
    radius, theta, phi, er, tangents = _source_frames(source_u)
    Y, dtheta, dphi = _harmonics(theta, phi, _DEGREE)
    coefficients = np.zeros((len(source_relative_m), _MODES, 3))
    st = np.maximum(np.sin(theta), 1e-14)
    et = tangents[:, 0, :]
    ep = tangents[:, 1, :]
    for mode, (ell, _) in enumerate(_modes(_DEGREE)):
        if ell == 0:
            continue
        gradient_u = radius[:, None] ** (ell - 1) * (
            ell * Y[:, mode, None] * er
            + dtheta[:, mode, None] * et
            + (dphi[:, mode] / st)[:, None] * ep
        )
        scale = float(sigma) * float(radius_scale_m) ** 2 * float(2 * ell + 1)
        coefficients[:, mode, :] = gradient_u / scale
    return coefficients


class _Head:
    N = _MODES
    block_size = 5 * _MODES

    def __init__(self, center_mm, radius_scale_mm, coefficients):
        self.center_m = center_mm / 1000.0
        self.radius_scale_m = radius_scale_mm / 1000.0
        quad = _quadrature()
        harmonics = _harmonics(quad["theta"], quad["phi"], _DEGREE)
        self.boundaries = [_boundary(c, quad, harmonics) for c in coefficients]
        if np.any(np.diff([b["radius"] for b in self.boundaries], axis=0) <= 0):
            raise ValueError("HGA interfaces must be strictly nested")
        self.system = self._assemble_matrix()
        self.inner = self.boundaries[0]
        del self.boundaries

    def _interface_blocks(
        self, boundary: dict[str, np.ndarray], sigma: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        weights = boundary["integration_weights"] * boundary["graph_jacobian_u"]
        potential_scale = self.radius_scale_m**2
        current_scale = sigma * self.radius_scale_m
        test_basis = boundary["test_basis"]
        p_reg = _projection(test_basis, boundary["regular"], weights * potential_scale)
        p_dec = _projection(test_basis, boundary["decaying"], weights * potential_scale)
        j_reg = _projection(
            test_basis, boundary["regular_normal"], weights * current_scale
        )
        j_dec = _projection(
            test_basis, boundary["decaying_normal"], weights * current_scale
        )
        return p_reg, p_dec, j_reg, j_dec

    def _assemble_matrix(self) -> np.ndarray:
        N = self.N
        A = np.zeros((self.block_size, self.block_size), dtype=float)
        inner_brain = self._interface_blocks(self.boundaries[0], CONDUCTIVITY[0])
        inner_skull = self._interface_blocks(self.boundaries[0], CONDUCTIVITY[1])
        outer_skull = self._interface_blocks(self.boundaries[1], CONDUCTIVITY[1])
        outer_scalp = self._interface_blocks(self.boundaries[1], CONDUCTIVITY[2])
        skin_scalp = self._interface_blocks(self.boundaries[2], CONDUCTIVITY[2])
        inner_p_r, _, inner_j_r, _ = inner_brain
        inner_skull_p_r, inner_skull_p_d, inner_skull_j_r, inner_skull_j_d = inner_skull
        outer_skull_p_r, outer_skull_p_d, outer_skull_j_r, outer_skull_j_d = outer_skull
        outer_scalp_p_r, outer_scalp_p_d, outer_scalp_j_r, outer_scalp_j_d = outer_scalp
        _, _, skin_j_r, skin_j_d = skin_scalp
        # Match potential and normal current at the inner skull.
        A[0:N, 0:N] = inner_p_r
        A[0:N, N : 2 * N] = -inner_skull_p_r
        A[0:N, 2 * N : 3 * N] = -inner_skull_p_d
        A[N : 2 * N, 0:N] = inner_j_r
        A[N : 2 * N, N : 2 * N] = -inner_skull_j_r
        A[N : 2 * N, 2 * N : 3 * N] = -inner_skull_j_d
        # Enforce the same conditions at the outer skull.
        A[2 * N : 3 * N, N : 2 * N] = outer_skull_p_r
        A[2 * N : 3 * N, 2 * N : 3 * N] = outer_skull_p_d
        A[2 * N : 3 * N, 3 * N : 4 * N] = -outer_scalp_p_r
        A[2 * N : 3 * N, 4 * N : 5 * N] = -outer_scalp_p_d
        A[3 * N : 4 * N, N : 2 * N] = outer_skull_j_r
        A[3 * N : 4 * N, 2 * N : 3 * N] = outer_skull_j_d
        A[3 * N : 4 * N, 3 * N : 4 * N] = -outer_scalp_j_r
        A[3 * N : 4 * N, 4 * N : 5 * N] = -outer_scalp_j_d
        # Replace the constant zero-current equation by a zero-mean scalp gauge.
        A[4 * N : 5 * N, 3 * N : 4 * N] = skin_j_r
        A[4 * N : 5 * N, 4 * N : 5 * N] = skin_j_d
        gauge_test = self.boundaries[2]["test_basis"][:, 0:1]
        gauge_weights = (
            self.boundaries[2]["integration_weights"]
            * self.boundaries[2]["graph_jacobian_u"]
            * self.radius_scale_m**2
        )
        gauge_p_r = _projection(
            gauge_test, self.boundaries[2]["regular"], gauge_weights
        )
        gauge_p_d = _projection(
            gauge_test, self.boundaries[2]["decaying"], gauge_weights
        )
        A[4 * N, :] = 0.0
        A[4 * N, 3 * N : 4 * N] = gauge_p_r[0]
        A[4 * N, 4 * N : 5 * N] = gauge_p_d[0]
        return A

    def source_rhs(self, sources_m):
        relative = sources_m - self.center_m[None, :]
        source_u = relative / float(self.radius_scale_m)
        source_r = np.linalg.norm(source_u, axis=1)
        inner = self.inner
        min_inner = float(np.min(np.linalg.norm(inner["points_u"], axis=1)))
        valid = source_r < (min_inner - 1e-10)
        coeff = _source_coefficients(relative, self.radius_scale_m)
        primary_value = np.einsum("qn,bno->qbo", inner["decaying"], coeff)
        primary_normal = np.einsum("qn,bno->qbo", inner["decaying_normal"], coeff)
        weights = inner["integration_weights"] * inner["graph_jacobian_u"]
        rhs_v = -np.einsum(
            "qn,qbo->nbo",
            inner["test_basis"],
            weights[:, None, None] * self.radius_scale_m**2 * primary_value,
        )
        rhs_j = -np.einsum(
            "qn,qbo->nbo",
            inner["test_basis"],
            weights[:, None, None]
            * float(CONDUCTIVITY[0])
            * self.radius_scale_m
            * primary_normal,
        )
        rhs = np.zeros((self.block_size, len(sources_m), 3), dtype=float)
        rhs[0 : self.N] = rhs_v
        rhs[self.N : 2 * self.N] = rhs_j
        # Use the Cartesian primary field where the centred series cannot converge.
        if np.any(~valid):
            invalid = np.where(~valid)[0]
            x_m = self.center_m[None, :] + self.radius_scale_m * inner["points_u"]
            normal = inner["normal"]
            d = x_m[:, None, :] - sources_m[invalid][None, :, :]
            distance = np.linalg.norm(d, axis=2)
            if np.any(distance <= 1e-12):
                raise ValueError(
                    "source/interface coincidence in direct primary fallback"
                )
            inv_r3 = 1.0 / np.maximum(distance**3, 1e-300)
            inv_r5 = 1.0 / np.maximum(distance**5, 1e-300)
            primary = d * inv_r3[:, :, None] / (4.0 * np.pi * float(CONDUCTIVITY[0]))
            nd = np.einsum("qi,qbi->qb", normal, d)
            primary_grad = (
                normal[:, None, :] * inv_r3[:, :, None]
                - 3.0 * nd[:, :, None] * d * inv_r5[:, :, None]
            ) / (4.0 * np.pi * float(CONDUCTIVITY[0]))
            area_weights = weights[:, None, None] * self.radius_scale_m**2
            direct_v = -np.einsum(
                "qn,qbo->nbo", inner["test_basis"], area_weights * primary
            )
            direct_j = -np.einsum(
                "qn,qbo->nbo",
                inner["test_basis"],
                area_weights * float(CONDUCTIVITY[0]) * primary_grad,
            )
            rhs[0 : self.N, invalid, :] = direct_v
            rhs[self.N : 2 * self.N, invalid, :] = direct_j
        return rhs

    def receiver(self, electrodes_m):
        points = (electrodes_m - self.center_m) / self.radius_scale_m
        regular, _ = _solid_basis(points, _DEGREE, False)
        decaying, _ = _solid_basis(points, _DEGREE, True)
        return np.column_stack((np.zeros((len(points), 3 * self.N)), regular, decaying))


def _points(positions):
    xyz = np.asarray(positions, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected finite positions with shape (count, 3)")
    return xyz


def build_hga_leadfields(
    vertices_mm,
    electrodes_mm,
    *,
    center_mm,
    radius_scale_mm,
    log_radius_coefficients,
    frequencies_hz=(15.0, 29.0),
):
    """Assemble unreferenced XYZ leads from degree-12 log-radius coefficients.

    Coordinates and scale are in millimetres in one Cartesian frame. The three
    rows of coefficients describe the inner skull, outer skull and skin.
    Each row expands log(radius / radius_scale) in the real harmonic basis.
    """
    center = np.asarray(center_mm, dtype=float)
    coefficients = np.asarray(log_radius_coefficients, dtype=float)
    scale = float(radius_scale_mm)
    if (
        center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale)
        or scale <= 0
        or coefficients.shape != (3, _MODES)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError(
            "expected an XYZ center, positive scale and (3,169) coefficients"
        )
    sources = _points(vertices_mm) / 1000.0
    electrodes = _points(electrodes_mm) / 1000.0
    head = _Head(center, scale, coefficients)
    sensor = head.receiver(electrodes)
    rhs = np.empty((head.block_size, len(sources), 3))
    for start in range(0, len(sources), 64):
        rhs[:, start : start + 64] = head.source_rhs(sources[start : start + 64])
    return hga_leadfields(head.system, sensor, rhs, frequencies_hz)
