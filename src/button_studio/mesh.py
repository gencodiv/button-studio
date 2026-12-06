"""Mesh containers and fail-closed geometry validation.

A Button Studio mesh is a numpy ``float64`` vertex array ``V`` (N, 3) in metres
plus an ``int64`` face array ``F`` (M, 3). The body must be a **single
edge-connected**, closed, consistently outward-oriented triangular 2-manifold
without self-intersections, with a single-cycle link at every vertex (no
pinched vertices); the garment is an open triangular mesh. The gauge never
"repairs" silently: an invalid mesh is refused with a :class:`ValidationError`
carrying the reason.

Scale contract: coordinates are metres and validation is scale-invariant —
there is no implicit rescaling and no absolute size bound. The exact
intersection tests use relative (scale-invariant) guards. Degeneracy is
exact: a triangle is degenerate if its area-normal is zero, or at or below
``1e-30`` m², the absolute floor tied to the ray/triangle utility's
determinant guard. Such triangles are refused at validation time rather than
silently corrupting later measurements.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import (
    BVH,
    adjacent_tri_tri_improper,
    self_candidate_pairs,
    tri_tri_intersect,
)

#: Area-normal threshold (m²) matching the absolute ``|det| < 1e-30`` guard in
#: the ray/triangle utility. Triangles at or below it are invisible to that
#: test. (The segment/triangle test uses a relative, scale-invariant guard.)
_INTERSECTION_AREA_GUARD_M2 = 1e-30


class ValidationError(ValueError):
    """Raised when a body or garment mesh violates the geometry contract."""


@dataclass
class Mesh:
    """A triangle mesh in metres, ``y up, +z front``."""

    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (M, 3) int64
    region: Optional[np.ndarray] = None  # (N,) int64 region index
    region_names: Optional[List[str]] = None
    name: str = "mesh"

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def sha256(self) -> str:
        """Deterministic content hash of the geometry bytes.

        Only positions and topology participate; labels and provenance do not.
        """
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.vertices).tobytes())
        h.update(np.ascontiguousarray(self.faces).tobytes())
        return h.hexdigest()

    def face_vertices(self, fi: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        i0, i1, i2 = self.faces[fi]
        return (self.vertices[i0], self.vertices[i1], self.vertices[i2])


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume about the first vertex (positive if outward-oriented)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tris = v[f] - v[0]
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()) / 6.0


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit face normals (winding-derived), shape (M, 3)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tris = v[f]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return n / norm


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals, shape (N, 3).

    Each vertex normal is the normalised sum of the (unnormalised) face
    normals of its incident faces, which weights by triangle area. For a
    closed consistently-oriented mesh these point outward.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tris = v[f]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])  # (M,3), 2x area
    acc = np.zeros_like(v)
    np.add.at(acc, f[:, 0], fn)
    np.add.at(acc, f[:, 1], fn)
    np.add.at(acc, f[:, 2], fn)
    norm = np.linalg.norm(acc, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return acc / norm


def _edge_key(i: int, j: int) -> Tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _edge_orientations(vertices: np.ndarray, faces: np.ndarray):
    """Return ``(edge_count, edge_signed)`` dicts.

    ``edge_count`` maps each undirected edge to its face count (manifold check).
    ``edge_signed`` maps each directed edge to a set of face indices, used to
    verify that every interior edge is traversed once in each direction
    (consistent orientation).
    """
    edge_count: Dict[Tuple[int, int], int] = {}
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi, (i0, i1, i2) in enumerate(faces.tolist()):
        for (a, b) in ((i0, i1), (i1, i2), (i2, i0)):
            key = _edge_key(a, b)
            edge_count[key] = edge_count.get(key, 0) + 1
            edge_faces.setdefault(key, []).append(fi)
    return edge_count, edge_faces


def validate_body(mesh: Mesh) -> Dict[str, object]:
    """Validate the body contract (Section 5.1 / 5.7 of ADR.md).

    The body must be a single edge-connected, closed, consistently
    outward-oriented triangular 2-manifold without self-intersections, in
    metres. Every vertex link must be a single cycle (pinched vertices —
    shells touching at one vertex — are non-manifold and refused).
    Disconnected components — disjoint, nested, or overlapping shells — are
    not supported: the signed field's sign tests assume one outward-oriented
    volume.

    Returns a dict of diagnostic facts about the body. Raises
    :class:`ValidationError` on the first violation (fail-closed).
    """
    v = mesh.vertices
    f = mesh.faces
    _check_shape(v, f, mesh.name)
    _check_finite(v, mesh.name)
    _check_degenerate(v, f, mesh.name)
    _check_nonmanifold(v, f, mesh.name, closed=True)
    _check_vertex_links(v, f, mesh.name)
    _check_closed_oriented(v, f, mesh.name)
    _check_connected(v, f, mesh.name)
    _check_outward(v, f, mesh.name)
    _check_self_intersection(v, f, mesh.name)

    return {
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
        "watertight": True,
        "connected": True,
        "outward_oriented": True,
        "self_intersecting_triangle_pairs": 0,
    }


def validate_garment(mesh: Mesh) -> Dict[str, object]:
    """Validate the garment contract (open mesh allowed, no >2 shared edges)."""
    v = mesh.vertices
    f = mesh.faces
    _check_shape(v, f, mesh.name)
    _check_finite(v, mesh.name)
    _check_degenerate(v, f, mesh.name)
    _check_nonmanifold(v, f, mesh.name, closed=False)

    return {
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
    }


def _check_shape(v: np.ndarray, f: np.ndarray, name: str) -> None:
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValidationError(f"{name}: vertices must be an (N, 3) array")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValidationError(f"{name}: faces must be an (M, 3) array")
    if v.shape[0] == 0 or f.shape[0] == 0:
        raise ValidationError(f"{name}: mesh is empty")
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise ValidationError(f"{name}: face index out of bounds")


def _check_finite(v: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(v)):
        bad = int(np.sum(~np.isfinite(v)))
        raise ValidationError(f"{name}: {bad} non-finite vertex coordinate(s)")


def _check_degenerate(v: np.ndarray, f: np.ndarray, name: str) -> None:
    tris = v[f]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(n, axis=1)
    bad = int(np.sum(area2 <= 0.0))
    if bad > 0:
        raise ValidationError(f"{name}: {bad} degenerate triangle(s) (zero area)")
    below_guard = int(np.sum(area2 <= _INTERSECTION_AREA_GUARD_M2))
    if below_guard > 0:
        raise ValidationError(
            f"{name}: {below_guard} degenerate triangle(s) at or below the "
            f"intersection guard ({_INTERSECTION_AREA_GUARD_M2:g} m^2 "
            "area-normal); the ray/triangle utility cannot see them"
        )


def _check_nonmanifold(
    v: np.ndarray, f: np.ndarray, name: str, closed: bool
) -> None:
    edge_count, _ = _edge_orientations(v, f)
    for key, count in edge_count.items():
        if closed:
            if count != 2:
                raise ValidationError(
                    f"{name}: non-manifold edge {key} shared by {count} faces "
                    "(body must be a closed 2-manifold)"
                )
        else:
            if count > 2:
                raise ValidationError(
                    f"{name}: non-manifold edge {key} shared by {count} faces"
                )


def _check_closed_oriented(v: np.ndarray, f: np.ndarray, name: str) -> None:
    """Every interior edge must be traversed once in each direction.

    On a closed manifold this verifies consistent orientation: an edge shared
    by exactly two faces is consistently oriented iff the two faces traverse it
    in opposite directions.
    """
    directed: Dict[Tuple[int, int], int] = {}
    for i0, i1, i2 in f.tolist():
        for (a, b) in ((i0, i1), (i1, i2), (i2, i0)):
            directed[(a, b)] = directed.get((a, b), 0) + 1
    for (a, b), count in directed.items():
        rev = directed.get((b, a), 0)
        if count != rev:
            raise ValidationError(
                f"{name}: inconsistent orientation at edge ({a},{b}) "
                f"(forward {count}, reverse {rev})"
            )


def _check_outward(v: np.ndarray, f: np.ndarray, name: str) -> None:
    vol = signed_volume(v, f)
    if vol <= 0.0:
        raise ValidationError(
            f"{name}: signed volume {vol:.6e} <= 0 (not outward-oriented)"
        )


def _check_vertex_links(v: np.ndarray, f: np.ndarray, name: str) -> None:
    """Every vertex link must be a single cycle (manifold vertex).

    The link of vertex ``v`` is the polygon formed by the edges opposite ``v``
    in its incident faces. On a closed 2-manifold it is one cycle: every link
    vertex has degree 2 and the link is connected. Two shells touching at one
    vertex produce two disjoint cycles (a pinched, non-manifold vertex) and
    are refused even though each shell is individually closed and outward.
    """
    incident: Dict[int, List[Tuple[int, int]]] = {}
    for i0, i1, i2 in f.tolist():
        tri = (i0, i1, i2)
        for k, vert in enumerate(tri):
            incident.setdefault(vert, []).append(
                (tri[(k + 1) % 3], tri[(k + 2) % 3])
            )
    for vert in sorted(incident):
        adj: Dict[int, List[int]] = {}
        for a, b in incident[vert]:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        for node in sorted(adj):
            if len(adj[node]) != 2:
                raise ValidationError(
                    f"{name}: non-manifold vertex link at vertex {vert} "
                    f"(link vertex {node} has {len(adj[node])} link edges)"
                )
        start = min(adj)
        seen = {start}
        prev, cur = None, start
        while True:
            nbrs = adj[cur]
            nxt = nbrs[0] if nbrs[0] != prev else nbrs[1]
            if nxt == start:
                break
            prev, cur = cur, nxt
            seen.add(cur)
        if len(seen) != len(adj):
            raise ValidationError(
                f"{name}: non-manifold vertex link at vertex {vert}: "
                f"{len(adj)} link vertices in multiple cycles (pinched vertex; "
                "shells touching at a vertex are not supported)"
            )


def _check_connected(v: np.ndarray, f: np.ndarray, name: str) -> None:
    """The body must be one edge-connected surface (faces linked by shared edges).

    Disconnected components — disjoint, nested, or overlapping shells — are
    refused: an inward or nested component breaks the sign tests even when the
    aggregate signed volume is positive. Vertex-only contact does not connect
    faces (and is separately refused by the vertex-link check). With one
    connected component, the aggregate outward check is exactly the
    per-component orientation check.
    """
    n_faces = f.shape[0]
    parent = list(range(n_faces))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_face_of_edge: Dict[Tuple[int, int], int] = {}
    for fi, (i0, i1, i2) in enumerate(f.tolist()):
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = _edge_key(a, b)
            if key in first_face_of_edge:
                ra, rb = find(first_face_of_edge[key]), find(fi)
                if ra != rb:
                    parent[ra] = rb
            else:
                first_face_of_edge[key] = fi
    n_components = len({find(fi) for fi in range(n_faces)})
    if n_components != 1:
        raise ValidationError(
            f"{name}: body must be a single connected closed surface; found "
            f"{n_components} components (disjoint, nested, or overlapping "
            "shells are not supported)"
        )


def _check_self_intersection(v: np.ndarray, f: np.ndarray, name: str) -> None:
    """Exact triangle-triangle self-intersection test (Möller 1997).

    Pairs sharing no vertex: any intersection is improper. Pairs sharing a
    vertex or edge: tested for intersection *beyond* the shared simplex
    (:func:`~button_studio.geometry.adjacent_tri_tri_improper`) — sharing a
    simplex is how valid manifold neighbours touch, but faces that cross
    elsewhere while sharing a vertex are still self-intersecting. Candidate
    search is the deterministic BVH broad phase, including pairs within a
    single leaf.
    """
    bvh = BVH(v, f)
    hits: List[Tuple[int, int]] = []
    for i, j in self_candidate_pairs(bvh):
        shared = set(f[i].tolist()) & set(f[j].tolist())
        a, b, c = (v[f[i, k]] for k in range(3))
        d, e, g = (v[f[j, k]] for k in range(3))
        if not shared:
            improper = tri_tri_intersect(a, b, c, d, e, g)
        else:
            sv = v[min(shared)] if len(shared) == 1 else None
            improper = adjacent_tri_tri_improper(a, b, c, d, e, g, len(shared), sv)
        if improper:
            hits.append((int(i), int(j)))
    if hits:
        raise ValidationError(
            f"{name}: self-intersecting body: {len(hits)} intersecting "
            f"triangle pair(s), first ({hits[0][0]}, {hits[0][1]})"
        )


def ensure_outward(mesh: Mesh) -> Mesh:
    """Return a copy with faces reversed if the signed volume is negative.

    Used by deterministic body builders so that outward orientation is a
    *consequence of construction*, not an assumption of the caller.
    """
    if signed_volume(mesh.vertices, mesh.faces) < 0.0:
        mesh = Mesh(
            vertices=mesh.vertices,
            faces=mesh.faces[:, ::-1],
            region=mesh.region,
            region_names=mesh.region_names,
            name=mesh.name,
        )
    return mesh
