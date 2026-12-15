"""Joint trust-region refinement in local triangular coordinates."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from .evidence import amplitude_fit, loss_score
from .geometry import Center, GeometryError

MIN_SPACING_MM = 8.0
RADIUS_MM = 5.0
DERIVATIVE_FRACTION = 0.002


def family_layout(atoms):
    return [(a.family, a.lift.shape[1]) for a in atoms]


def same_origin(original, local, tolerance):
    """Remove column signs before testing the physical lift at a chart switch."""
    if family_layout(original) != family_layout(local):
        return False
    for a, b in zip(original, local, strict=True):
        if not np.array_equal(a.rows, b.rows):
            return False
        phases = np.sum(a.lift.conj() * b.lift, axis=0)
        phases = np.divide(
            phases, abs(phases), out=np.ones_like(phases), where=abs(phases) > 0
        )
        for baseline, trial in ((a.lift, b.lift), (a.forward, b.forward)):
            if np.linalg.norm(
                baseline - trial * phases.conj()
            ) > tolerance * np.linalg.norm(baseline):
                return False
    return True


def intrinsic_interval(mesh, a, b):
    """Certified distance bounds on the piecewise planar surface."""
    if mesh.components[a.face] != mesh.components[b.face]:
        return np.inf, np.inf
    chord = float(np.linalg.norm(mesh.position(a) - mesh.position(b)))
    if a.face == b.face:
        return chord, chord
    da, db = (mesh.distances(c) for c in (a, b))
    common = np.isfinite(da) & np.isfinite(db)
    lo = max(chord, float(np.max(abs(da[common] - db[common]))))
    hi = float(np.min(da[common] + db[common]))
    if hi + 1e-8 < lo:
        raise GeometryError("intrinsic distance bounds disagree")
    return lo, max(lo, hi)


def fisher(covariance, directions, weights, nu):
    """Expected proper-complex Student-t covariance score curvature."""
    r = covariance.shape[-1]
    curv = np.zeros((directions.shape[1], directions.shape[1]))
    for cov, ds, weight in zip(covariance, directions, weights, strict=True):
        lower_factor = np.linalg.cholesky(cov)
        m = []
        for a in ds:
            left = solve_triangular(lower_factor, a, lower=True, check_finite=False)
            m.append(
                solve_triangular(
                    lower_factor, left.conj().T, lower=True, check_finite=False
                )
                .conj()
                .T
            )
        m = np.asarray(m)
        gram = np.einsum("pij,qji->pq", m, m).real
        tr = np.trace(m, axis1=-2, axis2=-1).real
        curv += weight * ((nu + r) * gram - np.outer(tr, tr)) / (nu + r + 1.0)
    return (curv + curv.T) / 2.0


def trust_solution(gradient, curvature):
    """Minimize the fixed local model on a product of triangles."""
    eye = np.eye(len(gradient))
    gsize = max(float(np.max(abs(gradient))), float(np.max(abs(curvature))), 1e-12)
    damped = curvature + 1.0e-6 * gsize * eye
    blocks = eye.reshape(-1, 2, len(gradient)).sum(axis=1)

    def evaluate(x):
        hx = damped @ x
        return float(x @ (gradient + 0.5 * hx) / gsize), (gradient + hx) / gsize

    solved = minimize(
        evaluate,
        np.zeros(len(gradient)),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * len(gradient),
        constraints=(
            {
                "type": "ineq",
                "fun": lambda x: 1.0 - blocks @ x,
                "jac": lambda _: -blocks,
            },
        ),
        options={"maxiter": 18, "ftol": 1e-13},
    )
    x = np.maximum(solved.x.reshape(-1, 2), 0.0)
    # Remove roundoff-only violations at a simplex boundary.
    x /= np.maximum(x.sum(axis=1, keepdims=True), 1.0)
    change = -evaluate(x.ravel())[0] * gsize
    legal = np.all(solved.x >= -1e-8) and np.all(blocks @ solved.x <= 1.0 + 1e-8)
    return bool(solved.success and legal), change, x


@dataclass(frozen=True)
class Chart:
    face: int
    origin: np.ndarray
    rays: np.ndarray
    derivative: np.ndarray

    def position(self, coordinates):
        return Center(
            self.face, tuple(self.origin + np.asarray(coordinates) @ self.rays)
        )


def contribution(atoms, gamma):
    return np.einsum("fa,afij->fij", gamma, np.asarray([a.covariance for a in atoms]))


def choose_chart(head, vertex, atoms, gamma, score, covariance, weights, nu):
    if not np.any(gamma > 0):
        return None
    current = contribution(atoms, gamma)
    charts = []
    for face, local in np.argwhere(head.mesh.faces == vertex):
        bary = np.eye(3)[local]
        origin = Center(int(face), tuple(bary[1:]))
        try:
            initial = head.group(vertex, geometry=origin)
            if not same_origin(atoms, initial, 1e-8):
                continue
            bary_rays = np.delete(np.eye(3) - bary, local, axis=0)
            xyz = bary_rays @ head.mesh.vertices[head.mesh.faces[face]]
            fraction = np.minimum(1.0, RADIUS_MM / np.linalg.norm(xyz, axis=1))
            rays = bary_rays[:, 1:] * fraction[:, None]
            # Sample two linearly independent rays strictly inside the face.
            # This avoids taking derivatives across a chart seam or at an edge insertion.
            mix = np.array([[0.8, 0.2], [0.2, 0.8]])
            probes = origin.barycentric[1:] + DERIVATIVE_FRACTION * mix @ rays
            groups = [
                head.group(vertex, geometry=Center(int(face), tuple(uv)))
                for uv in probes
            ]
            if any(family_layout(g) != family_layout(atoms) for g in groups):
                continue
            changes = np.stack(
                [
                    (contribution(g, gamma) - current) / DERIVATIVE_FRACTION
                    for g in groups
                ],
                axis=1,
            )
            derivative = np.einsum("pq,fqij->fpij", np.linalg.inv(mix), changes)
            g = np.einsum("fij,fpji->p", score, derivative).real
            h = fisher(covariance, derivative, weights, nu)
            success, decrease, _ = trust_solution(g, h)
            if success:
                charts.append(
                    (decrease, int(face), Chart(int(face), bary[1:], rays, derivative))
                )
        except (GeometryError, np.linalg.LinAlgError, FloatingPointError):
            continue
    winner = min(charts, key=lambda c: (-c[0], c[1])) if charts else None
    return None if winner is None else winner[2]


def atoms_at(head, geometry, *, point_only=False):
    groups = [
        head.group(site, center, point_only=point_only)
        for site, center in geometry.items()
    ]
    if not all(groups):
        raise GeometryError("no visible spatial family at a selected site")
    return tuple(a for group in groups for a in group)


def _identity(atoms):
    return [(a.center, a.family, a.rank) for a in atoms]


def refine(head, geom, model, fitted, build):
    """Make one joint step, retaining the variance fit if either guard fails."""
    ys = head.data
    _, score = loss_score(fitted.covariance, ys, model.nu, derivative=True)
    counts = np.asarray([y.shape[1] for y in ys], float)
    weights = counts / counts.sum()
    charts = {}
    for site in geom:
        selected = [i for i, atom in enumerate(model.atoms) if atom.center == site]
        chart = choose_chart(
            head,
            site,
            tuple(model.atoms[i] for i in selected),
            np.broadcast_to(fitted.gamma[selected], (len(ys), len(selected))),
            score,
            fitted.covariance,
            weights,
            model.nu,
        )
        if chart is not None:
            charts[site] = chart
    if not charts:
        return geom, model, fitted
    dc = np.concatenate([chart.derivative for chart in charts.values()], axis=1)
    g = np.einsum("fij,fpji->p", score, dc).real
    h = fisher(fitted.covariance, dc, weights, model.nu)
    success, decrease, step = trust_solution(g, h)
    if not success or decrease <= 1e-7:
        return geom, model, fitted
    mesh = head.mesh
    for fraction in (1.0, 0.4):
        shifts = iter(step * fraction)
        new = {
            site: charts[site].position(next(shifts)) if site in charts else c
            for site, c in geom.items()
        }
        try:
            if any(
                np.linalg.norm(mesh.position(new[v]) - mesh.position(geom[v]))
                > RADIUS_MM + 1e-8
                for v in geom
            ):
                continue
            if any(
                intrinsic_interval(mesh, new[i], new[j])[0] + 1e-8
                < min(MIN_SPACING_MM, intrinsic_interval(mesh, geom[i], geom[j])[0])
                for i, j in combinations(geom, 2)
            ):
                continue
            atoms = atoms_at(head, new)
            if _identity(atoms) != _identity(model.atoms):
                continue
            candidate = build(atoms, new)
        except GeometryError:
            continue
        at_old = np.r_[fitted.gamma, fitted.noise] / candidate.scale
        if candidate.evaluate(at_old)[0] > fitted.loss + 1e-8:
            continue
        update = amplitude_fit(candidate, (model.atoms, fitted))
        if update.converged and update.loss < fitted.loss - 1e-7:
            return new, candidate, update
        break
    return geom, model, fitted
