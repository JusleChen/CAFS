"""Intrinsic distances, triangular coordinates and the five CAFS spatial families."""

from dataclasses import dataclass

import numpy as np
from pygeodesic import geodesic
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .evidence import Atom


class GeometryError(ValueError):
    pass


class InvalidFamily(GeometryError):
    pass


@dataclass(frozen=True)
class Center:
    face: int
    uv: tuple[float, float]

    @property
    def barycentric(self):
        u, v = self.uv
        return np.array([1 - u - v, u, v], dtype=float)


class Surface:
    """Triangular source space in millimetres, with component-local geodesics."""

    def __init__(self, vertices, faces):
        if not np.issubdtype(np.asarray(faces).dtype, np.integer):
            raise GeometryError("face indices must be integers")
        self.vertices = np.array(vertices, dtype=float, copy=True)
        self.faces = np.array(faces, dtype=int, copy=True)
        if (
            self.vertices.ndim != 2
            or self.vertices.shape[1] != 3
            or not np.isfinite(self.vertices).all()
            or self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not len(self.faces)
            or self.faces.min() < 0
            or self.faces.max() >= len(self.vertices)
        ):
            raise GeometryError("invalid mesh")
        if len(np.unique(np.sort(self.faces, axis=1), axis=0)) != len(self.faces):
            raise GeometryError("duplicate triangle")
        self.points = self.vertices[self.faces]
        self.edges = self.points[:, 1:] - self.points[:, :1]
        cross = np.cross(self.edges[:, 0], self.edges[:, 1])
        norms = np.linalg.norm(cross, axis=1)
        if np.any(norms <= 1e-10):
            raise GeometryError("degenerate triangle")
        self.normals = cross / norms[:, None]
        self.areas = np.zeros(len(self.vertices))
        np.add.at(self.areas, self.faces.ravel(), np.repeat(norms / 6, 3))
        if np.any(self.areas <= 0):
            raise GeometryError("unused vertex")
        edge_to_faces = {}
        self.face_edges = []
        for fi, face in enumerate(self.faces):
            keys = [
                tuple(sorted((int(i), int(j)))) for i, j in zip(face, np.roll(face, -1))
            ]
            self.face_edges.append(keys)
            for key in keys:
                edge_to_faces.setdefault(key, []).append(fi)
        if any(len(adjacent) > 2 for adjacent in edge_to_faces.values()):
            raise GeometryError("non-manifold edge")
        self.components = np.full(len(self.faces), -1, dtype=int)
        self.parts = {}
        for fi in range(len(self.faces)):
            if self.components[fi] >= 0:
                continue
            component = fi
            self.components[fi] = component
            pending = [fi]
            members = []
            while pending:
                f = pending.pop()
                members.append(f)
                for key in self.face_edges[f]:
                    for nbr in edge_to_faces[key]:
                        if self.components[nbr] < 0:
                            self.components[nbr] = component
                            pending.append(nbr)
            indices = np.unique(self.faces[members])
            self.parts[component] = (indices, members)
        self.exact = {}
        self.cache = {}
        for part, (ids, faces_in_part) in self.parts.items():
            triangles = np.searchsorted(ids, self.faces[faces_in_part]).astype(np.int32)
            points = np.ascontiguousarray(self.vertices[ids])
            face_map = {f: i for i, f in enumerate(faces_in_part)}
            if len(ids) < 4:
                exact = None
            else:
                exact = geodesic.PyGeodesicAlgorithmExact(points, triangles)
            self.exact[part] = (ids, points, triangles, face_map, exact)
        self.metric = EdgeMetric(self)

    def position(self, center):
        if (
            not 0 <= center.face < len(self.faces)
            or not np.isfinite(center.barycentric).all()
            or np.min(center.barycentric) < -1e-12
        ):
            raise GeometryError("center outside legal triangle")
        return center.barycentric @ self.points[center.face]

    def vertex_center(self, vertex):
        face, local = np.argwhere(self.faces == vertex)[0]
        return Center(int(face), ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))[local])

    def distances(self, center):
        """Insert an off-grid center into the mesh and propagate within its component."""
        self.position(center)
        part = self.components[center.face]
        face = self.faces[center.face]
        bary = center.barycentric
        key = (part, int(face[np.argmax(bary)])) if max(bary) >= 1 - 1e-12 else center
        if key in self.cache:
            return self.cache[key]
        ids, points, triangles, face_map, algo = self.exact[part]
        d = np.full(len(self.vertices), np.inf)
        if algo is None:
            dist = np.linalg.norm(points - self.position(center), axis=1)
        elif max(bary) >= 1 - 1e-12:
            source = int(np.searchsorted(ids, face[np.argmax(bary)]))
            dist, _ = algo.geodesicDistances(np.array([source], dtype=np.int32), None)
        else:
            # An interior point splits one triangle. An edge point splits all incident faces.
            new = len(points)
            candidate = []
            face_ids = np.searchsorted(ids, face)
            if np.min(bary) > 1e-12:
                f = face_map[center.face]
                i, j, k = triangles[f]
                candidate = [(i, j, new), (j, k, new), (k, i, new)]
                other = np.delete(triangles, f, axis=0)
            else:
                ends = set(face_ids[bary > 1e-12])
                if len(ends) != 2:
                    raise GeometryError("ambiguous geodesic insertion")
                keep = []
                for triangle in triangles:
                    if ends.issubset(triangle):
                        for i, j, k in (
                            tuple(np.roll(triangle, -shift)) for shift in range(3)
                        ):
                            if {i, j} == ends:
                                candidate.extend(((i, new, k), (new, j, k)))
                                break
                    else:
                        keep.append(triangle)
                other = np.array(keep, dtype=np.int32).reshape(-1, 3)
            with_point = geodesic.PyGeodesicAlgorithmExact(
                np.ascontiguousarray(np.vstack((points, self.position(center)))),
                np.ascontiguousarray(np.vstack((other, candidate)), dtype=np.int32),
            )
            dist, _ = with_point.geodesicDistances(
                np.array([new], dtype=np.int32), None
            )
            dist = dist[:-1]
        if not np.isfinite(dist).all() or np.max(dist) > 1e5:
            raise GeometryError(
                "invalid/disconnected intrinsic distance in a component"
            )
        d[ids] = dist
        self.cache[key] = d
        return d


class EdgeMetric:
    """Shortest paths on mesh edges for spacing candidate sites."""

    def __init__(self, mesh):
        self.mesh = mesh
        e = np.vstack(
            [mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]
        )
        e = np.unique(np.sort(e, axis=1), axis=0)
        w = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1)
        self.graph = csr_matrix(
            (np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
            shape=(len(mesh.vertices),) * 2,
        )
        self.ceil = 2 * np.linalg.norm(np.ptp(mesh.vertices, axis=0))
        self.paths = {}

    def distances(self, left, right):
        for v in left:
            if v not in self.paths:
                self.paths[v] = dijkstra(self.graph, indices=v, directed=False)
        D = np.array([self.paths[v][right] for v in left])
        return np.where(np.isfinite(D), D, self.ceil)


NAMES = ("point", "narrow", "flat_top", "coherent", "dual_mode")


def taper(distance, inner, outer):
    t = np.clip((distance - inner) / (outer - inner), 0, 1)
    return 1 - t * t * (3 - 2 * t)


def unit(vector):
    length = np.linalg.norm(vector)
    if length <= 1e-14:
        raise InvalidFamily("empty or zero spatial basis")
    return vector / length


def spatial_basis(surface, center, name):
    """Return unit spatial modes and their relative prior variances."""
    point = surface.position(center)
    area = np.sqrt(surface.areas)
    face = surface.faces[center.face]
    if name == "point":
        amplitude = np.zeros(len(area))
        amplitude[face] = center.barycentric / area[face]
        return unit(amplitude)[:, None], (1.0,)
    d = surface.distances(center)
    if name in ("narrow", "coherent"):
        sigma = 12.0 if name == "narrow" else 22.0
        profile = np.exp(-0.5 * (d / sigma) ** 2) * taper(d, 2.75 * sigma, 3 * sigma)
    elif name == "flat_top":
        profile = taper(d, 18.0, 22.0)
        inside = d <= 18.0
        if (
            inside.sum() < 3
            or np.linalg.matrix_rank(
                surface.vertices[inside] - surface.vertices[inside].mean(axis=0),
                tol=1e-10,
            )
            < 2
        ):
            raise InvalidFamily("flat_top inner disk lacks three noncollinear vertices")
    elif name == "dual_mode":
        profile = taper(d, 0.0, 22.0)
    else:
        raise ValueError("unknown spatial family")
    u = unit(area * profile)
    if name != "dual_mode":
        return u[:, None], (1.0,)
    normal = surface.normals[center.face]
    tangent = surface.edges[center.face, 0]
    tangent = tangent / np.linalg.norm(tangent)
    axes = np.column_stack([tangent, np.cross(normal, tangent)])
    # The center translation cancels when subtracting the weighted mean.
    xy = (surface.vertices - point) @ axes
    rho = u**2
    x = xy - rho @ xy
    scatter = x.T @ (rho[:, None] * x)
    eig, basis = np.linalg.eigh(scatter)
    if eig[1] <= 0 or (eig[1] - eig[0]) / eig[1] < 0.10:
        raise InvalidFamily("dual_mode tangent eigenvalue gap")
    e = basis[:, 1]
    major = axes @ e
    if major[np.argmax(abs(major))] < 0:
        e = -e
    contrast = x @ e
    raw = u * contrast
    orthogonal = raw - u * (u @ raw)
    if (
        np.linalg.norm(orthogonal) < 1
        or rho[contrast > 0].sum() < 0.10
        or rho[contrast < 0].sum() < 0.10
    ):
        raise InvalidFamily("dual_mode insufficient signed support")
    return np.column_stack((u, unit(orthogonal))), (0.75, 0.25)


class SourceSpace:
    """XYZ lead matrices and observations expressed in the same sensor coordinates."""

    def __init__(self, vertices_mm, faces, leadfield, observations):
        if isinstance(observations, np.ndarray) and observations.ndim == 2:
            observations = (observations,)
        data = tuple(np.asarray(y, dtype=np.complex128) for y in observations)
        if not data:
            raise ValueError("at least one frequency is required")
        self.mesh = Surface(vertices_mm, faces)
        self.size = len(self.mesh.vertices)
        lead = np.asarray(leadfield)
        lead = np.asarray(
            lead, dtype=np.complex128 if np.iscomplexobj(lead) else np.float64
        )
        if lead.ndim == 2:
            lead = np.repeat(lead[None], len(data), axis=0)
        if (
            lead.ndim != 3
            or lead.shape[0] != len(data)
            or lead.shape[1] < 1
            or lead.shape[2] != 3 * self.size
            or not np.all(np.isfinite(lead))
        ):
            raise ValueError("expected one finite sensor-by-XYZ matrix per band")
        self.lead = lead
        self.r = lead.shape[1]
        if any(
            y.ndim != 2
            or len(y) != self.r
            or y.shape[1] < 2
            or not np.isfinite(y).all()
            for y in data
        ):
            raise ValueError(
                "observations must align with the lead and have at least two snapshots"
            )
        self.data = data
        self.reference_scale = float(np.linalg.norm(lead) / np.sqrt(lead.size))
        xyz = lead.reshape(len(data), self.r, self.size, 3)
        self.trace = np.sum(abs(xyz) ** 2, axis=(1, 3))
        strength = np.mean(self.trace, axis=0)
        self.visible = strength > 1e-12 * np.median(strength)
        if not self.visible.any():
            raise ValueError("no observable vertices")
        self._groups = {}

    def _project(self, vertex, geometry, family):
        basis, weights = spatial_basis(self.mesh, geometry, family)
        raw = np.kron(
            np.sqrt(self.mesh.areas)[:, None] * basis * np.sqrt(weights), np.eye(3)
        )
        rows = np.flatnonzero(np.any(raw != 0, axis=1))
        source = raw[rows]
        forward = self.lead[:, :, rows] @ source
        n = np.sqrt(np.mean(np.sum(abs(forward) ** 2, axis=(1, 2))) / 3)
        floor = 1e-6 * self.reference_scale
        if not np.isfinite(n) or n <= floor:
            raise GeometryError("sub-floor visibility")
        stacked = forward.reshape(-1, forward.shape[-1])
        spec = np.linalg.svd(stacked, compute_uv=False)
        rank = int(np.sum(spec > spec[0] * 1e-3))
        if family == "dual_mode":
            base, second = stacked[:, :3], stacked[:, 3:]
            u, s, _ = np.linalg.svd(base, full_matrices=False)
            kept = s > spec[0] * 1e-3
            sub = u[:, kept]
            eta = (
                np.linalg.norm(second - sub @ (sub.conj().T @ second)) ** 2
                / np.linalg.norm(stacked) ** 2
            )
            if not kept.any() or rank <= kept.sum() or eta <= 1e-6:
                raise GeometryError("second spatial mode is invisible")
        return Atom(vertex, family, forward / n, rows, source / n, rank)

    def group(self, vertex, geometry, *, point_only=False):
        key = (vertex, geometry, point_only)
        if key not in self._groups:
            group = []
            for family in ("point",) if point_only else NAMES:
                try:
                    group.append(self._project(vertex, geometry, family))
                except GeometryError:
                    # Local support and observable rank can exclude individual families.
                    continue
            self._groups[key] = tuple(group)
        return self._groups[key]
