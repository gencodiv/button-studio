"""Mesh containers and fail-closed geometry validation.

A Button Studio mesh is a numpy ``float64`` vertex array ``V`` (N, 3) in metres
plus an ``int64`` face array ``F`` (M, 3). The body must be a closed,
consistently outward-oriented triangular manifold; the garment is an open
triangular mesh. The gauge never "repairs" silently: an invalid mesh is
refused with a :class:`ValidationError` carrying the reason.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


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
    """Signed volume of a closed mesh (positive if outward-oriented)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tris = v[f]  # (M, 3, 3)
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

    Returns a dict of diagnostic facts about the body. Raises
    :class:`ValidationError` on the first violation (fail-closed).
    """
    v = mesh.vertices
    f = mesh.faces
    _check_shape(v, f, mesh.name)
    _check_finite(v, mesh.name)
    _check_degenerate(v, f, mesh.name)
    _check_nonmanifold(v, f, mesh.name, closed=True)
    _check_closed_oriented(v, f, mesh.name)
    _check_outward(v, f, mesh.name)

    return {
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
        "watertight": True,
        "outward_oriented": True,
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
