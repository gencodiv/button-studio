"""Signed-distance gauge over a closed, outward-oriented body mesh.

This is the measurement instrument. It reads only vertex positions and
topology (it never trusts a producer), and returns the signed distance from
the body surface to a query point:

* ``sdf > 0``  → the point is outside (ease),
* ``sdf == 0`` → the point is on the surface (contact),
* ``sdf < 0``  → the point is inside the body volume (penetration).

The magnitude is the exact Euclidean distance to the closest surface point
(point-to-triangle, not vertex-to-vertex). The sign is decided by the primary
test (dot product with the outward normal at the closest point) and verified
by a ray-parity fallback at ambiguous points (closest point on an edge or
vertex, where a single face normal is not authoritative). A disagreement
between the two is surfaced in the result, never silently averaged.

When the primary test is *inconclusive* at a non-zero distance (the offset is
exactly tangent to the returned face normal, ``dot == 0``), the ray-parity
fallback decides the sign. Zero is reserved for genuine contact (the query
point lies on the surface); a positive true distance is never reported as
zero. With ``parity="never"`` an inconclusive primary test cannot be decided:
the result is flagged ``ambiguous`` and carries distance 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import BVH, barycentric_coords
from .mesh import Mesh, face_normals

#: Deterministic ray directions for the parity test. Three non-axis-aligned
#: unit vectors are used with a majority vote, so an isolated vertex/edge hit
#: in one direction does not corrupt the result.
_PARITY_DIRS = [
    np.array([0.5773502691896258, 0.5773502691896258, 0.5773502691896258]),
    np.array([0.2672612419124244, 0.5345224838248488, 0.8017837257372732]),  # [1,2,3]/√14
    np.array([0.8017837257372732, 0.2672612419124244, 0.5345224838248488]),  # [3,1,2]/√14
]

#: Barycentric threshold below which the closest point is treated as lying on
#: an edge or vertex (and therefore possibly ambiguous for the normal test).
_EDGE_BARY_EPS = 1e-9


@dataclass
class SdfResult:
    distance: float  # signed distance in metres
    closest_point: np.ndarray
    face_index: int
    normal_sign: int  # -1, 0, or +1 from the primary (normal) test
    parity_inside: Optional[bool]  # ray-parity fallback (None if not run)
    ambiguous: bool  # normal test and parity disagree, or undecidable


class SignedDistanceField:
    """Signed distance from a closed, outward-oriented body mesh."""

    def __init__(self, body: Mesh):
        self.body = body
        self.bvh = BVH(body.vertices, body.faces)
        self.face_normals = face_normals(body.vertices, body.faces)

    def signed_distance(
        self, p: np.ndarray, parity: str = "auto"
    ) -> SdfResult:
        """Signed distance at ``p``.

        ``parity`` selects when the ray-parity fallback runs:

        * ``"auto"`` (default) — at ambiguous points (closest point on an
          edge/vertex) and whenever the primary normal test is inconclusive
          (``dot == 0`` at non-zero distance), where a single face normal is
          not authoritative.
        * ``"always"`` — run it at every non-surface point (used in tests).
        * ``"never"`` — trust the primary normal test unconditionally. An
          inconclusive primary test then yields distance 0 with
          ``ambiguous=True`` (undecidable, not contact).
        """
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

        parity_inside: Optional[bool] = None
        ambiguous = False

        run_parity = (
            parity == "always"
            or (
                parity == "auto"
                and dist > 0.0
                and (on_edge_or_vertex or normal_sign == 0)
            )
        )
        if run_parity:
            parity_inside = self._ray_parity_inside(p)
            parity_sign = -1 if parity_inside else 1
            if normal_sign != 0 and parity_sign != normal_sign:
                ambiguous = True

        if dist == 0.0:
            # Genuine contact: the query point lies on the surface.
            signed = 0.0
        elif normal_sign != 0:
            signed = float(normal_sign) * dist
        elif parity_inside is not None:
            # Inconclusive primary test (dot == 0 off the surface, e.g. the
            # closest point is a vertex/edge and the offset is tangent to the
            # returned face). The parity fallback decides the sign; the true
            # distance must not collapse to zero.
            signed = (-1.0 if parity_inside else 1.0) * dist
        else:
            # parity="never" and the primary test is inconclusive: undecidable.
            ambiguous = True
            signed = 0.0
        return SdfResult(
            distance=signed,
            closest_point=q,
            face_index=fi,
            normal_sign=normal_sign,
            parity_inside=parity_inside,
            ambiguous=ambiguous,
        )

    def signed_distances(self, points: np.ndarray, parity: str = "auto") -> np.ndarray:
        """Signed distances for an (N, 3) array of query points (metres).

        Batch convenience API: it returns the ``distance`` field of each
        per-point result and does **not** surface the ``ambiguous`` flag.
        Callers that must detect sign disagreements (normal test vs. ray
        parity) should use :meth:`signed_distance` per point and inspect
        ``ambiguous`` — the dress-and-inspect checker does exactly this and
        reports disagreeing samples.
        """
        out = np.empty(points.shape[0], dtype=np.float64)
        for i in range(points.shape[0]):
            out[i] = self.signed_distance(points[i], parity=parity).distance
        return out

    def ray_parity_inside(self, p: np.ndarray) -> bool:
        """True if ``p`` is strictly inside the closed body, by ray parity.

        Public so tests can verify the fallback directly against analytic
        shapes. Casts a fixed-direction ray and counts surface crossings.
        """
        return self._ray_parity_inside(p)

    def _ray_parity_inside(self, p: np.ndarray) -> bool:
        # Majority vote over three deterministic directions, so an isolated
        # vertex/edge hit in one direction does not flip the result.
        votes = 0
        for direction in _PARITY_DIRS:
            if self._count_crossings(p, direction) % 2 == 1:
                votes += 1
        return votes >= 2

    def _count_crossings(self, p: np.ndarray, direction: np.ndarray) -> int:
        return len(self.bvh.ray_crossings(p, direction))
