"""Residual RAP nomination and rank-adaptive oriented RAP."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .centers import MIN_SPACING_MM
from .evidence import fold_map


def _signal_subspace(y: np.ndarray, rank: int) -> np.ndarray:
    rank = max(1, min(int(rank), min(y.shape)))
    left, _, _ = linalg.svd(y, full_matrices=False, check_finite=False)
    return np.asarray(left[:, :rank], dtype=np.complex128)


def _orthonormal_basis(matrix: np.ndarray, tolerance: float = 1.0e-10) -> np.ndarray:
    left, singular, _ = linalg.svd(matrix, full_matrices=False, check_finite=False)
    if singular.size == 0 or singular[0] <= 0.0:
        return np.empty((matrix.shape[0], 0), dtype=np.complex128)
    keep = singular > tolerance * singular[0]
    return np.asarray(left[:, keep], dtype=np.complex128)


def _selected_residual(lead, data, groups):
    columns = [3 * site + axis for site in groups for axis in range(3)]
    coefficients, _, _, _ = linalg.lstsq(
        lead[:, columns], data, cond=1.0e-10, check_finite=False
    )
    estimate = np.zeros((lead.shape[1], data.shape[1]), dtype=np.complex128)
    estimate[columns] = coefficients
    return data - lead @ estimate


class PackedBasis:
    """Apply all XYZ subspaces at once and resolve ties with the scalar trace."""

    def __init__(self, a):
        group_size = 3
        bases = tuple(
            _orthonormal_basis(a[:, j : j + 3]) for j in range(0, a.shape[1], 3)
        )
        shape = (len(bases), group_size, a.shape[0])
        p = np.zeros(shape, dtype=complex)
        rank = np.asarray([b.shape[1] for b in bases])
        for j, (q, r) in enumerate(zip(bases, rank, strict=True)):
            p[j, :r] = q.conj().T
        self.bases, self.rank, self.group = bases, rank, group_size
        self.projections = p.reshape(-1, p.shape[-1])

    def choose(self, signal, excluded):
        projected = (self.projections @ signal).reshape(len(self.bases), self.group, -1)
        scores = np.sum(abs(projected) ** 2, axis=(1, 2)) / np.maximum(self.rank, 1)
        scores[excluded] = -np.inf
        # Floating-point ambiguity is arbitrated using the original scalar formula.
        scale = max(float(np.max(np.abs(scores[np.isfinite(scores)]))), 1.0)
        roundoff = (
            256
            * np.finfo(float).eps
            * max(signal.shape)
            * signal.shape[1]
            * self.group
            * scale
        )
        plausible = np.flatnonzero(scores >= scores.max() - roundoff)
        projector = signal @ signal.conj().T
        values = []
        for j in plausible:
            q = self.bases[j]
            v = (
                float(np.trace(q.conj().T @ projector @ q).real / self.rank[j])
                if self.rank[j]
                else 0.0
            )
            values.append(v)
        i = int(np.argmax(values))
        return int(plausible[i])


def _energy_rank(y):
    singular = np.linalg.svd(y, compute_uv=False)
    energy = np.cumsum(singular * singular)
    rank = int(np.searchsorted(energy, 0.8 * max(float(energy[-1]), 1e-15))) + 1
    return max(1, min(rank, 6, min(y.shape)))


def _nominate(lead, y, packed):
    count = min(_energy_rank(y), lead.shape[1] // 3)
    selected = []
    residual = y.copy()
    for i in range(count):
        signal = _signal_subspace(residual, count - i)
        selected.append(packed.choose(signal, selected))
        residual = _selected_residual(lead, y, selected)
    return selected


def _spaced(head, ordered):
    selected = []
    for v in ordered:
        if not head.visible[v]:
            continue
        if (
            selected
            and np.min(head.mesh.metric.distances(selected, [v])) < MIN_SPACING_MM
        ):
            continue
        selected.append(int(v))
        if len(selected) == 3:
            break
    return tuple(selected)


def compact_sites(head):
    votes = {}
    previous = None
    for field, y in zip(head.lead, head.data, strict=True):
        lead = np.asarray(field, dtype=np.complex128)
        if previous is None or not np.array_equal(previous, lead):
            packed = PackedBasis(lead)
            previous = lead
        for j, v in enumerate(_nominate(lead, y, packed)):
            votes[v] = votes.get(v, 0.0) + 1 / (j + 1)
    return _spaced(head, sorted(votes, key=lambda v: (-votes[v], v)))


def adjoint(a):
    return a.conj().swapaxes(-2, -1)


def hermitian(a):
    return (a + adjoint(a)) / 2.0


def block_view(lead):
    r, columns = lead.shape
    return lead.reshape(r, columns // 3, 3).transpose(1, 0, 2)


def sample_cov(y):
    return hermitian(y @ adjoint(y) / y.shape[1])


def inverse_sqrt_on_range(mats, rtol=1e-10):
    vals, basis = np.linalg.eigh(hermitian(mats))
    keep = vals > rtol * np.maximum(vals[..., -1:], np.finfo(float).tiny)
    scale = np.divide(
        1.0, np.sqrt(np.maximum(vals, 0.0)), out=np.zeros_like(vals), where=keep
    )
    return (basis * scale[..., None, :]) @ adjoint(basis), keep.sum(axis=-1)


@dataclass
class Basis:
    q: np.ndarray
    ranks: np.ndarray
    local_sqrt_inverses: np.ndarray


def whitened_dictionary(lead):
    blocks = block_view(lead)
    invroot, rank = inverse_sqrt_on_range(adjoint(blocks) @ blocks)
    return Basis(blocks @ invroot, rank, invroot)


def band_subspace(y, r):
    u, s, _ = np.linalg.svd(y, full_matrices=False)
    return u[:, :r], s


def project_out(z, basis):
    return z - basis @ (adjoint(basis) @ z)


def rap_sequence(lead, y, rank, limit=None, *, truncate=True):
    """Project both column spans and estimate the best oriented dipole each recursion."""
    if rank == 0 or limit == 0:
        return []
    r = len(y)
    dictionary = whitened_dictionary(lead)
    forward = dictionary.q
    u, _ = band_subspace(y, rank)
    chosen, fields, steps = [], [], []
    available = min(rank, limit if limit is not None else rank)
    for i in range(available):
        if fields:
            full = np.column_stack(fields)
            q0, sigma, _ = np.linalg.svd(full, full_matrices=False)
            orth = q0[:, sigma > max(sigma[0] * 1e-10, 1e-20)]
        else:
            orth = np.zeros((r, 0), dtype=u.dtype)
        up, singular, _ = np.linalg.svd(project_out(u, orth), full_matrices=False)
        kept = np.count_nonzero(singular > 1e-10)
        if truncate:
            kept = min(kept, rank - i)
        if kept == 0:
            break
        # The location-dependent projected Gram matrices keep the orientation
        # optimization invariant to the initial per-location lead scaling.
        v = adjoint(orth) @ forward
        base_gram = adjoint(forward) @ forward
        root, ranks = inverse_sqrt_on_range(base_gram - adjoint(v) @ v, rtol=1e-10)
        xt = adjoint(forward) @ up[:, :kept]
        z = root @ xt
        yz = z @ adjoint(z)
        scores = np.linalg.eigvalsh(hermitian(yz))[:, -1]
        scores[~(ranks > 0)] = -np.inf
        scores[chosen] = -np.inf
        vertex = int(np.argmax(scores))
        if not np.isfinite(scores[vertex]):
            break
        _, coefficients = np.linalg.eigh(hermitian(yz[vertex]))
        ori = (
            dictionary.local_sqrt_inverses[vertex] @ root[vertex] @ coefficients[:, -1]
        )
        ori /= np.linalg.norm(ori)
        field = lead[:, 3 * vertex : 3 * vertex + 3] @ ori
        projected = project_out(field[:, None], orth)[:, 0]
        if np.linalg.norm(projected) <= 1e-10 * np.linalg.norm(field):
            raise FloatingPointError("rank-degenerate RAP proposal")
        chosen.append(vertex)
        fields.append(field)
        steps.append(
            {
                "vertex": vertex,
                "correlation2": float(np.clip(scores[vertex], 0.0, 1.0)),
                "orientation": ori,
                "effective_rank": int(kept),
            }
        )
    return steps


def wax_rank(observed):
    r, n = observed.shape
    eig = np.linalg.eigvalsh(observed @ observed.conj().T / n)[::-1]
    eig = np.maximum(eig, np.finfo(float).eps * max(eig[0], np.finfo(float).tiny))
    order = np.arange(r)
    tail = r - order
    s = np.cumsum(eig[::-1])[::-1] / tail
    meanlog = np.cumsum(np.log(eig[::-1]))[::-1] / tail
    mdl = n * tail * (np.log(s) - meanlog) + 0.5 * order * (2 * r - order) * np.log(n)
    return int(np.argmin(mdl))


def rank_for(y):
    if y.shape[1] > len(y):
        return wax_rank(y)
    bound = 1.492703670568604 * (1 + np.sqrt(len(y) / y.shape[1])) ** 2
    return min(y.shape[1], int(np.sum(np.linalg.eigvalsh(sample_cov(y)) > bound)))


def oriented_fields(lead, y, order, limit, *, truncate):
    steps = rap_sequence(lead, y, order, limit, truncate=truncate)
    sites = [s["vertex"] for s in steps]
    fields = [
        lead[:, 3 * v : 3 * v + 3] @ s["orientation"]
        for v, s in zip(sites, steps, strict=True)
    ]
    return sites, np.column_stack(fields) if fields else lead[:, :0]


def projected_sites(head, orders):
    """The common order is one, so each band contributes at most one site."""
    scans = []
    for lead, y, order in zip(head.lead, head.data, orders, strict=True):
        sites, fields = oriented_fields(lead, y, order, 1, truncate=True)
        power = np.zeros(head.size)
        if sites:
            estimate = np.linalg.lstsq(fields, y, rcond=1e-10)[0]
            power[sites] = np.mean(abs(estimate) ** 2, axis=1)
        scans.append(power)
    pooled = fold_map(np.asarray(scans))
    return _spaced(
        head, sorted(np.flatnonzero(pooled > 0), key=lambda v: (-pooled[v], v))
    )
