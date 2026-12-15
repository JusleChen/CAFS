"""Proper-complex Type-II inference with shared nonnegative spatial variances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


@dataclass(frozen=True)
class Atom:
    center: int
    family: str
    forward: np.ndarray
    rows: np.ndarray
    lift: np.ndarray
    rank: int

    @property
    def covariance(self):
        return self.forward @ self.forward.conj().swapaxes(-1, -2)


@dataclass(frozen=True)
class Fit:
    gamma: np.ndarray
    noise: np.ndarray
    covariance: np.ndarray
    loss: float
    projected: float
    converged: bool
    iterations: int
    evaluations: int
    message: str


def loss_score(covariances, ys, nu=6.0, *, derivative=False):
    """Mean NLL per complex snapshot, up to parameter-independent constants."""
    total = sum(y.shape[1] for y in ys)
    value = 0.0
    scores = []
    for covariance, y in zip(covariances, ys, strict=True):
        r, n = y.shape
        chol = cho_factor(covariance, lower=True, check_finite=False)
        solved = cho_solve(chol, y, check_finite=False)
        delta = np.einsum("it,it->t", y.conj(), solved).real
        delta = np.maximum(delta, 0.0)
        value += 2 * n * np.log(np.diag(chol[0]).real).sum()
        if nu is None:
            value += delta.sum()
            weights = np.ones(n)
        else:
            value += (nu + r) * np.log1p(delta / nu).sum()
            weights = (nu + r) / (nu + delta)
        if derivative:
            inverse = cho_solve(chol, np.eye(r), check_finite=False)
            score = n * inverse - (solved * weights) @ solved.conj().T
            scores.append((score + score.conj().T) / (2 * total))
    value = float(value / total)
    if not np.isfinite(value):
        raise FloatingPointError("nonfinite marginal objective")
    return value, np.asarray(scores)


class TypeII:
    """Exact variance optimization within a fixed layout and box constraints."""

    def __init__(self, ys, atoms, nu=6.0):
        self.ys = tuple(np.asarray(y, dtype=np.complex128) for y in ys)
        if (
            not self.ys
            or self.ys[0].ndim != 2
            or not all(
                y.ndim == 2
                and y.shape[0] == self.ys[0].shape[0]
                and y.size
                and np.isfinite(y).all()
                for y in self.ys
            )
        ):
            raise ValueError("invalid proper-complex observations")
        if nu is not None and not (nu > 1 and np.isfinite(nu)):
            raise ValueError("nu must exceed one for prior second moments")
        self.atoms = tuple(atoms)
        self.nu = nu
        self.frequencies = len(self.ys)
        self.r = self.ys[0].shape[0]
        self.identity = np.eye(self.r)
        self.scale = max(
            float(np.median([np.mean(abs(y) ** 2) for y in self.ys])), 1e-12
        )
        self.kernels = (
            np.stack([a.covariance for a in self.atoms], axis=1)
            if self.atoms
            else np.zeros((self.frequencies, 0, self.r, self.r), complex)
        )
        if self.kernels.shape != (self.frequencies, len(self.atoms), self.r, self.r):
            raise ValueError("atom and frequency layout are incompatible")
        self.lower = np.r_[np.zeros(len(self.atoms)), np.full(self.frequencies, 1e-5)]
        self.upper = np.r_[
            np.full(len(self.atoms), 100 * self.r), np.full(self.frequencies, 100.0)
        ]

    def scatter(self, gamma, noise):
        return (
            np.einsum("a,faij->fij", gamma, self.kernels)
            + noise[:, None, None] * self.identity
        )

    def evaluate(self, x):
        m = len(self.atoms)
        c = self.scatter(x[:m] * self.scale, x[m:] * self.scale)
        value, h = loss_score(c, self.ys, self.nu, derivative=True)
        g = np.einsum("fij,faji->a", h, self.kernels).real
        ng = np.trace(h, axis1=-2, axis2=-1).real
        grad = self.scale * np.r_[g, ng]
        if not np.isfinite(grad).all():
            raise FloatingPointError("nonfinite marginal score")
        return value, grad

    def fit(self, maxiter=120, warm=None):
        m = len(self.atoms)
        powers = np.asarray([np.mean(abs(y) ** 2) for y in self.ys])
        x0 = np.r_[np.zeros(m), powers / self.scale]
        if warm is not None:
            old, fit = warm
            amplitudes = {
                (a.center, a.family): g for a, g in zip(old, fit.gamma, strict=True)
            }
            x0 = np.r_[
                [
                    amplitudes.get((a.center, a.family), 0.0) / self.scale
                    for a in self.atoms
                ],
                fit.noise / self.scale,
            ]
        x0 = np.clip(x0, self.lower, self.upper)
        result = minimize(
            self.evaluate,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(self.lower, self.upper)),
            options={
                "maxiter": maxiter,
                "maxfun": 4 * maxiter,
                "gtol": 1e-7,
                "ftol": 1e-13,
                "maxcor": 16,
            },
        )
        x = result.x
        loss, grad = self.evaluate(x)
        residual = x - np.clip(x - grad, self.lower, self.upper)
        projected = float(np.max(abs(residual)) / self.r)
        gamma, noise = x[:m] * self.scale, x[m:] * self.scale
        return Fit(
            gamma,
            noise,
            self.scatter(gamma, noise),
            loss,
            projected,
            projected <= 1e-5,
            int(result.nit),
            int(result.nfev) + 1,
            str(result.message),
        )


def posterior(atoms, fit, ys, vertices, nu=6.0):
    """Return nodal second moments and retain the Student-t scale separately."""
    active = [(a, g) for a, g in zip(atoms, fit.gamma, strict=True) if g > 0]
    if not active:
        return np.zeros((len(ys), vertices)), np.zeros(len(ys))
    columns = sum(a.lift.shape[1] for a, _ in active)
    lift = np.zeros((3 * vertices, columns), complex)
    col = 0
    for atom, gamma in active:
        end = col + atom.lift.shape[1]
        lift[atom.rows, col:end] = np.sqrt(gamma) * atom.lift
        col = end
    occupied = np.flatnonzero(np.any(abs(lift) > 0, axis=1))
    compact = lift[occupied]
    maps, multipliers = [], []
    for i, y in enumerate(ys):
        forward = np.concatenate([np.sqrt(g) * a.forward[i] for a, g in active], axis=1)
        chol = cho_factor(fit.covariance[i], lower=True, check_finite=False)
        solved = cho_solve(chol, y, check_finite=False)
        mean = compact @ (forward.conj().T @ solved)
        covariance = np.eye(columns) - forward.conj().T @ cho_solve(
            chol, forward, check_finite=False
        )
        diag = np.einsum("ij,ij->i", compact @ covariance, compact.conj()).real
        if diag.min() < -1e-9 * max(float(abs(diag).max()), 1e-30):
            raise FloatingPointError("negative conditional variance")
        delta = np.einsum("it,it->t", y.conj(), solved).real
        scale = 1.0 if nu is None else float(np.mean((nu + delta) / (nu + len(y) - 1)))
        power = np.zeros(3 * vertices)
        power[occupied] = (
            np.mean(abs(mean) ** 2, axis=1) + np.maximum(diag, 0.0) * scale
        )
        maps.append(power.reshape(vertices, 3).sum(axis=1))
        multipliers.append(scale)
    return np.asarray(maps), np.asarray(multipliers)


def fold_map(maps):
    """Average unit-mass maps over nonempty frequency bands."""
    out = np.asarray(maps)
    powers = out.sum(axis=1)
    used = powers > 0
    return (
        np.mean(out[used] / powers[used, None], axis=0) if used.any() else out[0] * 0.0
    )


def residual(model, x):
    value, gradient = model.evaluate(x)
    pg = np.max(abs(x - np.clip(x - gradient, model.lower, model.upper))) / model.r
    return value, float(pg), gradient


def fisher_scale(model, x):
    size = len(model.atoms)
    physical = model.scatter(model.scale * x[:size], model.scale * x[size:])
    weights = np.array([z.shape[1] for z in model.ys], float)
    weights /= weights.sum()
    inv = np.linalg.inv(physical)
    out = np.zeros(size + model.frequencies)
    for f, p in enumerate(inv):
        product = p @ model.kernels[f]
        out[:size] += weights[f] * np.einsum("aij,aji->a", product, product).real
        out[size + f] = weights[f] * np.vdot(p, p).real
    # A change of optimization coordinates. The physical objective, bounds and stationarity check remain the same.
    return np.clip(1 / (model.scale * np.sqrt(np.maximum(out, 1e-24))), 1e-4, 1e4)


def amplitude_fit(problem, warm=None):
    """Refine the variance fit in Fisher-scaled coordinates if needed."""
    initial = problem.fit(warm=warm)
    if initial.converged:
        return initial
    count = len(problem.atoms)
    x = np.r_[initial.gamma, initial.noise] / problem.scale
    value, kkt = initial.loss, initial.projected
    trace = []
    for _ in range(4):
        scale = fisher_scale(problem, x)

        def evaluate(z, scale=scale):
            value, gradient = problem.evaluate(z * scale)
            return value, gradient * scale

        proposal = minimize(
            evaluate,
            x / scale,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(problem.lower / scale, problem.upper / scale, strict=True)),
            options={
                "maxiter": 180,
                "maxfun": 720,
                "ftol": 1e-14,
                "gtol": 1e-9,
                "maxcor": min(20, len(x)),
            },
        )
        candidate = np.clip(proposal.x * scale, problem.lower, problem.upper)
        moved, next_kkt, _ = residual(problem, candidate)
        accepted = moved <= value + 1e-10
        trace.append(
            {
                "iterations": int(proposal.nit),
                "evaluations": int(proposal.nfev),
                "loss": moved,
                "projected": next_kkt,
                "accepted": accepted,
            }
        )
        if not accepted:
            break
        x, value, kkt = candidate, moved, next_kkt
        if kkt <= 1e-5:
            break
    g = x[:count] * problem.scale
    noise = x[count:] * problem.scale
    ok = kkt <= 1e-5
    fit = Fit(
        g,
        noise,
        problem.scatter(g, noise),
        float(value),
        float(kkt),
        bool(ok),
        initial.iterations + sum(x["iterations"] for x in trace),
        initial.evaluations + sum(x["evaluations"] + 1 for x in trace),
        "qualified extension" if ok else "bounded extension did not qualify",
    )
    return fit


def rhs_columns(y, eye):
    """Pack real and imaginary observation parts with the precision identity RHS."""
    return np.concatenate((y.real, y.imag, eye), axis=1)


def packed_score(covariances, data, parts, nu):
    """Return the NLL and its real Hermitian differential on real covariance directions."""
    value = 0.0
    differentials = []
    total = sum(y.shape[1] for y in data)
    for cov, y, rhs in zip(covariances, data, parts, strict=True):
        n = y.shape[1]
        decomposition = cho_factor(cov, lower=True, check_finite=False)
        real, imag, precision = np.split(
            cho_solve(decomposition, rhs, check_finite=False), (n, 2 * n), axis=1
        )
        quadratic = np.maximum(np.sum(y.real * real + y.imag * imag, axis=0), 0.0)
        value += 2 * n * float(np.log(decomposition[0].diagonal()).sum())
        if nu is None:
            value += float(quadratic.sum())
            weight = np.ones(n)
        else:
            value += (nu + len(y)) * float(np.log1p(quadratic / nu).sum())
            weight = (nu + len(y)) / (nu + quadratic)
        differential = (
            n * precision - (real * weight) @ real.T - (imag * weight) @ imag.T
        )
        differentials.append((differential + differential.T) / (2 * total))
    value = float(value / total)
    gradient = np.stack(differentials)
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise FloatingPointError(
            "nonfinite proper-complex objective under the real covariance contract"
        )
    return value, gradient


class Penalized(TypeII):
    def __init__(self, data, atoms):
        super().__init__(data, atoms, 6.0)
        self.penalty = np.zeros(len(atoms) + len(data))

    def evaluate(self, x):
        value, grad = super().evaluate(x)
        return value + float(x @ self.penalty), grad + self.penalty


class CompactRange(Penalized):
    """Penalize the squared physical radius about each continuous center."""

    def __init__(self, data, atoms, head, geometry, anchor_scale):
        super().__init__(data, atoms)
        self.radius = []
        for atom in atoms:
            center = geometry[atom.center]
            path = head.mesh.distances(center)[atom.rows // 3]
            power = np.sum(abs(atom.lift) ** 2, axis=1)
            active = power > 0.0
            if not np.isfinite(path[active]).all():
                raise ValueError(
                    "atom crosses a disconnected surface in compact-radius prior"
                )
            self.radius.append(
                float(
                    np.sqrt(
                        np.sum(power[active] * path[active] ** 2)
                        / np.sum(power[active])
                    )
                )
            )
        for j, (atom, radius) in enumerate(zip(atoms, self.radius, strict=True)):
            self.penalty[j] = (radius / 22.0) ** 2 / anchor_scale[atom.center] / 3.0
        self.packed = not np.any(self.kernels.imag)
        self.rhs = (
            tuple(rhs_columns(y, self.identity) for y in self.ys) if self.packed else ()
        )

    def evaluate(self, x):
        if not self.packed:
            return super().evaluate(x)
        m = len(self.atoms)
        c = self.scatter(x[:m] * self.scale, x[m:] * self.scale).real
        value, grad = packed_score(c, self.ys, self.rhs, self.nu)
        spatial = np.einsum("fij,faji->a", grad, self.kernels.real)
        noise = np.trace(grad, axis1=-2, axis2=-1)
        return value + float(x @ self.penalty), self.scale * np.r_[
            spatial, noise
        ] + self.penalty


def current_per_coefficient(atom):
    return float(np.vdot(atom.lift, atom.lift).real)


def physical_ratio(atoms):
    point = {a.center: current_per_coefficient(a) for a in atoms if a.family == "point"}
    ratios = np.array([current_per_coefficient(a) / point[a.center] for a in atoms])
    if np.any(ratios <= 0.0) or not np.isfinite(ratios).all():
        raise ValueError(
            "all physical kernels need a finite positive same-site Point reference mass"
        )
    return ratios


def equal_strength(coefficient_rates, physical, sites, use):
    """Preserve the sum of extended-family rates at each site of the canonical basis."""
    rates = np.asarray(coefficient_rates, dtype=float)
    result = rates.copy()
    scales = {}
    for c in sorted(set(sites)):
        ix = use & (sites == c)
        if not np.any(ix):
            continue
        target, observed = (
            float(rates[ix].sum()),
            float((rates[ix] * physical[ix]).sum()),
        )
        if observed == 0.0 and target == 0.0:
            continue
        if min(target, observed) <= 0.0 or not np.isfinite(target + observed):
            raise ValueError(
                "squared-radius coefficients must have positive finite extended-family sums"
            )
        scales[int(c)] = target / observed
        result[ix] *= physical[ix] * scales[int(c)]
        if not np.isclose(result[ix].sum(), target, rtol=3.0e-15, atol=1.0e-18):
            raise ArithmeticError("inconsistent site penalty")
    return result, scales


class CurrentRadius(CompactRange):
    """Match physical strength within each site and retain its point penalty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        m = len(self.atoms)
        q = physical_ratio(self.atoms)
        sites = np.array([a.center for a in self.atoms])
        extended = np.array([a.family != "point" for a in self.atoms])
        self.penalty[:m], self.site_rate_scale = equal_strength(
            self.penalty[:m], q, sites, extended
        )


class PhysicalEnergy(Penalized):
    """Shrink the integrated squared current density relative to a point source."""

    def __init__(self, data, atoms, head):
        super().__init__(data, atoms)
        trace = head.trace / 3.0
        valid = trace.mean(axis=0) > 0.0
        density = 3.0 / np.maximum(trace.mean(axis=0) * head.mesh.areas, 1e-30)
        reference = float(np.median(density[valid]))
        energy = np.asarray(
            [
                np.sum(np.abs(atom.lift) ** 2 / head.mesh.areas[atom.rows // 3, None])
                for atom in atoms
            ]
        )
        self.penalty[: len(atoms)] = (
            0.06 * (self.nu / (self.nu - 1.0)) * energy / reference
        )
