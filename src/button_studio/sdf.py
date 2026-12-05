"""Signed-distance gauge over a closed, outward-oriented body mesh.

This is the measurement instrument. It reads only vertex positions and
topology (it never trusts a producer), and returns the signed distance from
the body surface to a query point:

* ``sdf > 0``  → the point is outside (ease),
* ``sdf == 0`` → the point is on the surface (contact),
* ``sdf < 0``  → the point is inside the body volume (penetration).

The magnitude is the exact Euclidean distance to the closest surface point
(point-to-triangle, not vertex-to-vertex). The sign is decided by the primary
test (dot product with the outward normal at the closest point) and checked
against a winding-number membership fallback at ambiguous points (closest
point on an edge or vertex, where a single face normal is not authoritative).

The fallback sums the signed solid angle of every body triangle seen from the
query point (Van Oosterom & Strackee 1983); for a closed, consistently
oriented mesh the sum is ±4π inside and 0 outside. Unlike ray-crossing
parity, it is continuous across shared edges and vertices — no boundary
counting rules, no majority vote over directions that symmetric queries can
defeat.

**Authoritative sign.** For a valid closed body, membership is authoritative:
when the fallback runs and disagrees with the primary normal test (possible
at sharp vertices, where several faces tie as closest and the returned face
normal need not reflect membership), the returned distance carries the
membership sign and ``ambiguous`` flags the disagreement as a diagnostic.
Disagreements are surfaced, never silently averaged, and the reported value
is the membership-correct one in both the single-point and batch APIs.

When the primary test is *inconclusive* at a non-zero distance (the offset is
exactly tangent to the returned face normal, ``dot == 0``), the fallback
decides the sign. Zero is reserved for genuine contact (the query point lies
on the surface); a positive true distance is never reported as zero. With
``fallback="never"`` an inconclusive primary test cannot be decided: the
result is flagged ``ambiguous`` and carries distance 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import BVH, barycentric_coords
from .mesh import Mesh, face_normals

#: Barycentric threshold below which the closest point is treated as lying on
#: an edge or vertex (and therefore possibly ambiguous for the normal test).
_EDGE_BARY_EPS = 1e-9


@dataclass
class SdfResult:
    distance: float  # signed distance in metres
    closest_point: np.ndarray
    face_index: int
    normal_sign: int  # -1, 0, or +1 from the primary (normal) test
    fallback_inside: Optional[bool]  # winding membership (None if not run)
    ambiguous: bool  # normal test and membership disagree, or undecidable


class SignedDistanceField:
    """Signed distance from a closed, outward-oriented body mesh."""

    def __init__(self, body: Mesh):
        self.body = body
        self.bvh = BVH(body.vertices, body.faces)
        self.face_normals = face_normals(body.vertices, body.faces)
        self._tris = body.vertices[body.faces]

    def signed_distance(
        self, p: np.ndarray, fallback: str = "auto"
    ) -> SdfResult:
        """Signed distance at ``p``.

        ``fallback`` selects when the winding-number membership test runs:

        * ``"auto"`` (default) — at ambiguous points (closest point on an
          edge/vertex) and whenever the primary normal test is inconclusive
          (``dot == 0`` at non-zero distance), where a single face normal is
          not authoritative.
        * ``"always"`` — run it at every non-surface point (used in tests).
        * ``"never"`` — trust the primary normal test unconditionally. An
          inconclusive primary test then yields distance 0 with
          ``ambiguous=True`` (undecidable, not contact), and sharp-vertex
          ties can carry the wrong sign; callers that need authoritative
          membership must not disable the fallback.
        """
        p = np.asarray(p, dtype=np.float64)
        fi, dist2, q = self.bvh.nearest(p)
        dist = float(np.sqrt(dist2))
        n = self.face_normals[fi]
        d = p - q
        dot = float(np.dot(d, n))

        if dist == 0.0:
            normal_sign = 0
        elif dot > 0.0:
            normal_sign = 1
        elif dot < 0.0:
            normal_sign = -1
        else:
            normal_sign = 0

        # Ambiguity: closest point on an edge or vertex of the face.
        a, b, c = (self.body.vertices[self.body.faces[fi, k]] for k in range(3))
        bary = barycentric_coords(q, a, b, c)
        on_edge_or_vertex = bool(np.min(bary) < _EDGE_BARY_EPS)

        fallback_inside: Optional[bool] = None
        ambiguous = False

        run_fallback = (
            fallback == "always"
            or (
                fallback == "auto"
                and dist > 0.0
                and (on_edge_or_vertex or normal_sign == 0)
            )
        )
        if run_fallback:
            fallback_inside = self._winding_inside(p)
            membership_sign = -1 if fallback_inside else 1
            if normal_sign != 0 and membership_sign != normal_sign:
                ambiguous = True

        if dist == 0.0:
            # Genuine contact: the query point lies on the surface.
            signed = 0.0
        elif fallback_inside is not None:
            # Membership is authoritative for a valid closed body; the
            # primary normal test is a local heuristic that can disagree at
            # sharp vertices and tangential ties.
            signed = (-1.0 if fallback_inside else 1.0) * dist
        elif normal_sign != 0:
            signed = float(normal_sign) * dist
        else:
            # fallback="never" and the primary test is inconclusive:
            # undecidable.
            ambiguous = True
            signed = 0.0
        return SdfResult(
            distance=signed,
            closest_point=q,
            face_index=fi,
            normal_sign=normal_sign,
            fallback_inside=fallback_inside,
            ambiguous=ambiguous,
        )

    def signed_distances(self, points: np.ndarray, fallback: str = "auto") -> np.ndarray:
        """Signed distances for an (N, 3) array of query points (metres).

        Batch convenience API: it returns the ``distance`` field of each
        per-point result — the same authoritative, membership-correct values
        as the single-point API — but does **not** surface the ``ambiguous``
        diagnostic flag. Callers that must detect sign disagreements (normal
        test vs. membership) should use :meth:`signed_distance` per point and
        inspect ``ambiguous`` — the dress-and-inspect checker does exactly
        this and reports disagreeing samples.
        """
        out = np.empty(points.shape[0], dtype=np.float64)
        for i in range(points.shape[0]):
            out[i] = self.signed_distance(points[i], fallback=fallback).distance
        return out

    def winding_inside(self, p: np.ndarray) -> bool:
        """True if ``p`` is strictly inside the closed body, by winding number.

        Public so tests can verify the fallback directly against analytic
        shapes. Sums the signed solid angle of every body triangle seen from
        ``p``; |sum| > 2π decides inside (the sum is ±4π inside, 0 outside).
        """
        return self._winding_inside(np.asarray(p, dtype=np.float64))

    def _winding_inside(self, p: np.ndarray) -> bool:
        # Van Oosterom & Strackee (1983) solid angle of a triangle, vectorised
        # over all faces. Continuous across shared edges/vertices: a hit on
        # an edge or vertex contributes the same total solid angle regardless
        # of how many triangles share it.
        a = self._tris[:, 0] - p
        b = self._tris[:, 1] - p
        c = self._tris[:, 2] - p
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", a, b) * lc
            + np.einsum("ij,ij->i", b, c) * la
            + np.einsum("ij,ij->i", c, a) * lb
        )
        total = float(np.sum(2.0 * np.arctan2(num, den)))
        return bool(abs(total) > 2.0 * np.pi)
