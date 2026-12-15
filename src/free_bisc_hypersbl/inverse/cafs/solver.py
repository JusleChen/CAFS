"""CAFS source reconstruction in projected sensor coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .centers import atoms_at, refine
from .evidence import (
    CompactRange,
    CurrentRadius,
    PhysicalEnergy,
    TypeII,
    amplitude_fit,
    fold_map,
    posterior,
)
from .geometry import Center, SourceSpace
from .selection import (
    compact_sites,
    oriented_fields,
    projected_sites,
    rank_for,
    sample_cov,
)


@dataclass(frozen=True)
class CAFSResult:
    """Per-band nodal second moments and area-corrected integrated power.

    The native map pools the nodal moments before any area conversion.
    The integral map converts each band before pooling. Sites are zero-based.
    """

    second_moment: np.ndarray
    native: np.ndarray
    integral: np.ndarray
    area_mm2: np.ndarray
    noise: np.ndarray
    sites: tuple[tuple[int, ...], ...]
    centers: dict[int, Center]
    orders: tuple[int, ...]
    projected_gradient: float
    qualified: bool


def _readout(head, moments, noise, sites, centers, orders, gap):
    area = head.mesh.areas
    if not np.isfinite(moments).all() or np.any(moments < 0):
        raise ArithmeticError("invalid nodal second moment")
    return CAFSResult(
        moments,
        fold_map(moments),
        fold_map(moments / area),
        area,
        np.asarray(noise),
        sites,
        centers,
        orders,
        float(gap),
        bool(gap <= 1e-5),
    )


def _spatial(head, sites, *, orders=()):
    """Fit shared spatial variances, then jointly refine continuous centers."""
    data = head.data
    geometry = {v: head.mesh.vertex_center(v) for v in sites}
    point = TypeII(data, atoms_at(head, geometry, point_only=True))
    seed = amplitude_fit(point)
    if not seed.converged:
        raise ArithmeticError("point initialization did not converge")
    scaled = {
        a.center: float(g / point.scale)
        for a, g in zip(point.atoms, seed.gamma, strict=True)
    }
    common = 0.5 * np.mean(list(scaled.values())) if scaled else 0.0
    anchors = {v: max(1.0, scaled[v], float(common)) for v in sites}

    def build(atoms, positions):
        if orders:
            return PhysicalEnergy(data, atoms, head)
        return CompactRange(data, atoms, head, positions, anchors)

    model = build(atoms_at(head, geometry), geometry)
    fit = amplitude_fit(model, (point.atoms, seed))
    if fit.converged and geometry:
        geometry, model, fit = refine(head, geometry, model, fit, build)

    if not orders:
        if not fit.converged:
            raise ArithmeticError("robust spatial fit did not converge")
        # Keep both the continuous centers and the per-band noise from the t6 fit.
        noise = fit.noise
        model = CurrentRadius(data, model.atoms, head, geometry, anchors)
        model.nu = None
        model.lower[len(model.atoms) :] = model.upper[len(model.atoms) :] = (
            noise / model.scale
        )
        fit = amplitude_fit(model, (model.atoms, fit))
        if not fit.converged or not np.allclose(
            fit.noise, noise, rtol=5.0e-13, atol=1.0e-15
        ):
            raise ArithmeticError("fixed-noise Gaussian refit did not qualify")
    moments, _ = posterior(model.atoms, fit, data, head.size, model.nu)
    return _readout(
        head,
        moments,
        fit.noise,
        (tuple(sites),) * len(data),
        geometry,
        orders,
        fit.projected,
    )


def solve_cafs_b(vertices_mm, faces, leadfield, observations) -> CAFSResult:
    """Five-family clinical B reconstruction with a matched Gaussian refit.

    Lead fields have shape (bands, sensors, 3*vertices), or (sensors, 3*vertices)
    for a shared field. Supply a sensor-by-snapshot matrix per band in the same
    whitened coordinates. The clinical waveform interface handles whitening.
    """
    head = SourceSpace(vertices_mm, faces, leadfield, observations)
    return _spatial(head, compact_sites(head))


def _fit_directed(lead, observation):
    r, k = lead.shape
    if k == 0:
        return np.empty(0), 0.0, float(np.mean(abs(observation) ** 2.0))
    norm = np.linalg.norm(lead, axis=0)
    u = lead / norm
    ls = np.linalg.lstsq(u, observation, rcond=1e-10)[0]
    scale = max(float(np.mean(abs(observation) ** 2)), 1e-15)
    sample = sample_cov(observation) / scale
    unit = np.eye(r)
    lower = np.r_[np.zeros(k), 1e-6]

    def objective(x, detail=False):
        c = (u * x[:-1]) @ u.conj().T + x[-1] * unit
        factor = cho_factor(c, lower=True, check_finite=False)
        inverse = cho_solve(factor, unit, check_finite=False)
        diff = inverse - inverse @ sample @ inverse
        gradient = np.r_[
            np.einsum("ri,ri->i", u.conj(), diff @ u).real, np.trace(diff).real
        ]
        nll = (
            2 * np.log(factor[0].diagonal().real).sum()
            + np.trace(inverse @ sample).real
        )
        return (float(nll), gradient, inverse) if detail else (float(nll), gradient)

    residual = observation - u @ ls
    start = np.maximum(
        np.r_[np.mean(abs(ls) ** 2, axis=1), np.mean(abs(residual) ** 2)] / scale, lower
    )
    point = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(v, None) for v in lower],
        options={"maxiter": 250, "maxls": 40, "ftol": 5e-15, "gtol": 5e-9},
    )
    x = np.maximum(point.x, lower)
    _, g, inv = objective(x, detail=True)
    gap = float(np.max(abs(x - np.maximum(x - g, lower))))
    gamma = x[:-1] * scale
    mean = (x[:-1] / norm)[:, None] * (u.conj().T @ inv @ observation)
    diag = np.einsum("ri,ri->i", u.conj(), inv @ u).real
    conditional = (gamma / norm**2) * np.maximum(1.0 - x[:-1] * diag, 0.0)
    moment = np.mean(abs(mean) ** 2, axis=1) + conditional
    if not np.isfinite(moment).all():
        raise FloatingPointError("Invalid rank-one physical posterior")
    return moment, gap, float(x[-1] * scale)


def solve_cafs_hga(vertices_mm, faces, leadfield, observations) -> CAFSResult:
    """Rank-adaptive CAFS-HGA-TypeII using projected multifrequency XYZ leads.

    Input axes match solve_cafs_b. The lower median band order selects a null
    map, a shared five-family fit, or separate directional fits for each band.
    """
    head = SourceSpace(vertices_mm, faces, leadfield, observations)
    orders = tuple(rank_for(y) for y in head.data)
    common = sorted(orders)[(len(orders) - 1) // 2]
    if common == 1:
        if all(y.shape[1] > head.r for y in head.data):
            sites = projected_sites(head, orders)
        else:
            sites = compact_sites(head)
        return _spatial(head, sites, orders=orders)
    moments = np.zeros((len(orders), head.size))
    if common == 0:
        noise = [float(np.mean(abs(y) ** 2)) for y in head.data]
        return _readout(head, moments, noise, ((),) * len(orders), {}, orders, 0.0)
    locations, noise, gaps = [], [], []
    for band, (lead, y, order) in enumerate(
        zip(head.lead, head.data, orders, strict=True)
    ):
        sites, fields = oriented_fields(lead, y, order, 8, truncate=False)
        power, gap, variance = _fit_directed(fields, y)
        moments[band, sites] = power
        locations.append(tuple(sites))
        noise.append(variance)
        gaps.append(gap)
    return _readout(head, moments, noise, tuple(locations), {}, orders, max(gaps))
