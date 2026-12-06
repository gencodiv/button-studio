"""Geometry primitives used by the independent checker.

All functions operate on ``numpy.float64`` arrays and are deterministic: for a
fixed input they produce the same bytes on any machine. No randomness, no
wall-clock dependence.

References
----------
* Möller, "A Fast Triangle-Triangle Intersection Test", Journal of Graphics
  Tools 2(2):25-30, 1997. https://doi.org/10.1080/10867651.1997.10487472
* Ericson, "Real-Time Collision Detection", Morgan Kaufmann, 2004
  (point-to-triangle closest-point and bounding-volume hierarchies).
* Möller & Trumbore, "Fast, Minimum Storage Ray/Triangle Intersection",
  Journal of Graphics Tools 2(1):21-28, 1997.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

FLOAT64 = np.float64
Vector3 = np.ndarray  # shape (3,)

_EPS = float(np.finfo(np.float64).eps)
#: Relative and absolute margins for floating-point lower bounds. A float64
#: box distance (clip, subtract, 3-term dot) overestimates the true value by
#: at most ~6 eps relative; 8 eps covers it, and the absolute floor covers
#: gradual underflow when the squared distance is subnormal.
_LB_REL = 8.0 * _EPS
_LB_ABS = 8.0 * _EPS * float(np.finfo(np.float64).tiny)


def _cross3(a: Vector3, b: Vector3) -> np.ndarray:
    """Cross product of two 3-vectors, bit-identical to ``np.cross``.

    Explicit components avoid numpy's axis-normalisation overhead on the
    hot intersection path (verified bit-identical over 200k random pairs
    spanning 24 orders of magnitude).
    """
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


def _aabb_disjoint_points(points_a, points_b) -> bool:
    """True if the axis-aligned boxes of two point sets are strictly separated.

    Pure comparisons (no arithmetic), so the decision is exact: a separating
    axis proves the convex hulls — and any triangles inside the boxes — are
    disjoint. Touching boxes are *not* separated.
    """
    for axis in range(3):
        lo_a = min(points_a[0][axis], points_a[1][axis], points_a[2][axis])
        hi_a = max(points_a[0][axis], points_a[1][axis], points_a[2][axis])
        lo_b = min(points_b[0][axis], points_b[1][axis], points_b[2][axis])
        hi_b = max(points_b[0][axis], points_b[1][axis], points_b[2][axis])
        if hi_a < lo_b or hi_b < lo_a:
            return True
    return False


def _shares_vertex(a, b, c, d, e, f) -> bool:
    """True if the two triangles have a bit-identical vertex coordinate.

    Closed triangles that share a vertex always intersect, so this is an
    exact fast acceptance. Bit patterns are compared (a ``-0.0``/``+0.0``
    pair is missed here and decided by the exact predicates instead).
    """
    first = {a.tobytes(), b.tobytes(), c.tobytes()}
    return bool(first.intersection((d.tobytes(), e.tobytes(), f.tobytes())))


_SUBNORMAL_FLOOR = 64.0 * float(np.finfo(np.float64).tiny)


def _orient2d_sign(p0, p1, p2) -> int:
    """Provable sign of a 2D orientation, or ``0`` when uncertain.

    Uses the same 16-eps relative margin as the coplanar overlap test plus a
    subnormal floor so underflowing intermediates always fall back to exact
    rational arithmetic.
    """
    term1 = (p1[0] - p0[0]) * (p2[1] - p0[1])
    term2 = (p1[1] - p0[1]) * (p2[0] - p0[0])
    value = term1 - term2
    bound = 16.0 * _EPS * (abs(term1) + abs(term2)) + _SUBNORMAL_FLOOR
    if not (np.isfinite(value) and np.isfinite(bound)):
        return 0
    if value > bound:
        return 1
    if value < -bound:
        return -1
    return 0


def _coplanar_shared_edge_proper(a, b, c, d, e, f, axis: int) -> bool:
    """Prove two coplanar edge-sharing triangles overlap only on that edge.

    Sound fast rejection: when the two opposite vertices lie provably on
    opposite sides of the shared-edge line, each triangle meets that line
    exactly in the shared edge, so the overlap has zero area. Any uncertainty
    (including degenerate projections) returns ``False`` and the exact
    clipping decides.
    """
    tri_a = (a, b, c)
    tri_b = (d, e, f)
    shared = [
        (i, j)
        for i in range(3)
        for j in range(3)
        if np.array_equal(tri_a[i], tri_b[j])
    ]
    if len(shared) != 2:
        return False
    (i0, _), (i1, _) = shared
    j0 = shared[0][1]
    j1 = shared[1][1]
    if i0 == i1 or j0 == j1:
        return False
    u, v = tri_a[i0], tri_a[i1]
    w1 = tri_a[3 - i0 - i1]
    w2 = tri_b[3 - j0 - j1]
    ax = [i for i in range(3) if i != axis]

    def proj(p):
        return (p[ax[0]], p[ax[1]])

    s1 = _orient2d_sign(proj(u), proj(v), proj(w1))
    s2 = _orient2d_sign(proj(u), proj(v), proj(w2))
    return s1 != 0 and s2 != 0 and s1 != s2


def _coplanar_shared_vertex_proper(a, b, c, d, e, f, shared_vertex, axis: int) -> bool:
    """Prove two coplanar vertex-sharing triangles meet only at that vertex.

    Sound fast rejection: a line through the shared vertex and one other
    vertex of either triangle separates the pair when the opposite triangle's
    two non-shared vertices lie provably strictly on the other side. Then the
    intersection is contained in the line and in the opposite triangle's
    intersection with it — the shared vertex alone. Uncertainty returns
    ``False`` and the exact segment tests decide.
    """
    rest_a = [p for p in (a, b, c) if not np.array_equal(p, shared_vertex)]
    rest_b = [p for p in (d, e, f) if not np.array_equal(p, shared_vertex)]
    if len(rest_a) != 2 or len(rest_b) != 2:
        return False
    ax = [i for i in range(3) if i != axis]

    def proj(p):
        return (p[ax[0]], p[ax[1]])

    s = proj(shared_vertex)
    a1, a2 = proj(rest_a[0]), proj(rest_a[1])
    b1, b2 = proj(rest_b[0]), proj(rest_b[1])
    for u, other in ((a1, a2), (a2, a1)):
        side = _orient2d_sign(s, u, other)
        if side == 0:
            continue
        if (
            _orient2d_sign(s, u, b1) == -side
            and _orient2d_sign(s, u, b2) == -side
        ):
            return True
    for u, other in ((b1, b2), (b2, b1)):
        side = _orient2d_sign(s, u, other)
        if side == 0:
            continue
        if (
            _orient2d_sign(s, u, a1) == -side
            and _orient2d_sign(s, u, a2) == -side
        ):
            return True
    return False


def triangle_normal(a: Vector3, b: Vector3, c: Vector3) -> np.ndarray:
    """Return the (unnormalised) normal ``(b - a) x (c - a)``.

    For a consistently wound triangle the length equals twice the area.
    """
    return np.cross(b - a, c - a)


def triangle_area(a: Vector3, b: Vector3, c: Vector3) -> float:
    """Return the area of the triangle (half the cross-product norm)."""
    return 0.5 * float(np.linalg.norm(triangle_normal(a, b, c)))


def _exact_point_triangle_closest(
    p: Vector3, a: Vector3, b: Vector3, c: Vector3
) -> Tuple[np.ndarray, float]:
    pv = [Fraction(float(value)) for value in p]
    av = [Fraction(float(value)) for value in a]
    bv = [Fraction(float(value)) for value in b]
    cv = [Fraction(float(value)) for value in c]

    def subtract(first, second):
        return [first[index] - second[index] for index in range(3)]

    def dot(first, second):
        return sum(first[index] * second[index] for index in range(3))

    ab = subtract(bv, av)
    ac = subtract(cv, av)
    ap = subtract(pv, av)
    d1 = dot(ab, ap)
    d2 = dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        q = av
    else:
        bp = subtract(pv, bv)
        d3 = dot(ab, bp)
        d4 = dot(ac, bp)
        if d3 >= 0 and d4 <= d3:
            q = bv
        else:
            vc = d1 * d4 - d3 * d2
            if vc <= 0 and d1 >= 0 and d3 <= 0:
                v = d1 / (d1 - d3)
                q = [av[index] + v * ab[index] for index in range(3)]
            else:
                cp = subtract(pv, cv)
                d5 = dot(ab, cp)
                d6 = dot(ac, cp)
                if d6 >= 0 and d5 <= d6:
                    q = cv
                else:
                    vb = d5 * d2 - d1 * d6
                    if vb <= 0 and d2 >= 0 and d6 <= 0:
                        w = d2 / (d2 - d6)
                        q = [av[index] + w * ac[index] for index in range(3)]
                    else:
                        va = d3 * d6 - d5 * d4
                        if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
                            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                            q = [
                                bv[index] + w * (cv[index] - bv[index])
                                for index in range(3)
                            ]
                        else:
                            denom = va + vb + vc
                            v = vb / denom
                            w = vc / denom
                            q = [
                                av[index] + v * ab[index] + w * ac[index]
                                for index in range(3)
                            ]
    offset = subtract(pv, q)
    distance_squared = dot(offset, offset)
    return (
        np.asarray([float(value) for value in q], dtype=np.float64),
        float(distance_squared),
    )


def point_triangle_closest(
    p: Vector3, a: Vector3, b: Vector3, c: Vector3
) -> Tuple[np.ndarray, float]:
    """Closest point on triangle ``abc`` to ``p``.

    Returns ``(q, dist2)`` where ``q`` is the closest surface point and
    ``dist2`` the squared distance. Uses the region-classification method from
    Ericson, *Real-Time Collision Detection* (2004), section 5.1.5, with an
    exact rational fallback for poorly conditioned triangles.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    bc = c - b
    edge_scale = max(
        float(np.dot(ab, ab)), float(np.dot(ac, ac)), float(np.dot(bc, bc))
    )
    normal_scale = float(np.linalg.norm(np.cross(ab, ac)))
    if 0.0 < normal_scale <= 1e-6 * edge_scale:
        return _exact_point_triangle_closest(p, a, b, c)

    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, float(np.dot(ap, ap))

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, float(np.dot(bp, bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = a + v * ab
        return q, float(np.dot(p - q, p - q))

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, float(np.dot(cp, cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = a + w * ac
        return q, float(np.dot(p - q, p - q))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + w * (c - b)
        return q, float(np.dot(p - q, p - q))

    denom = va + vb + vc
    v = vb / denom
    w = vc / denom
    q = a + v * ab + w * ac
    return q, float(np.dot(p - q, p - q))


def barycentric_coords(q: Vector3, a: Vector3, b: Vector3, c: Vector3) -> np.ndarray:
    """Barycentric coordinates ``(u, v, w)`` of ``q`` in triangle ``abc``.

    ``q`` is assumed to lie in the triangle's plane. ``u`` weights ``a``,
    ``v`` weights ``b``, ``w`` weights ``c``; ``u + v + w == 1``.
    """
    v0 = b - a
    v1 = c - a
    v2 = q - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-30:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return np.array([u, v, w])


def ray_triangle_intersect(
    origin: Vector3, direction: Vector3, a: Vector3, b: Vector3, c: Vector3
) -> Optional[float]:
    """Möller-Trumbore ray/triangle intersection.

    Returns the ray parameter ``t`` of the first intersection with the triangle,
    or ``None`` if the ray does not hit. Rays are treated as half-open ``t > 0``.
    """
    edge1 = b - a
    edge2 = c - a
    pvec = np.cross(direction, edge2)
    det = float(np.dot(edge1, pvec))
    if abs(det) < 1e-30:
        return None
    inv_det = 1.0 / det
    tvec = origin - a
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < 0.0 or u > 1.0:
        return None
    qvec = np.cross(tvec, edge1)
    v = float(np.dot(direction, qvec)) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None
    t = float(np.dot(edge2, qvec)) * inv_det
    if t <= 0.0:
        return None
    return t


def _tri_tri_coplanar(
    a: Vector3, b: Vector3, c: Vector3, d: Vector3, e: Vector3, f: Vector3
) -> bool:
    """2D overlap test for coplanar triangles (Möller 1997).

    Projects onto the axis-aligned plane that maximises the triangle areas and
    tests edge intersections and point containment.
    """
    def project(p: Vector3, axis: int) -> Tuple[float, float]:
        if axis == 0:
            return (float(p[1]), float(p[2]))
        if axis == 1:
            return (float(p[0]), float(p[2]))
        return (float(p[0]), float(p[1]))

    normal = _exact_normal(a, b, c)
    axis = max(range(3), key=lambda index: abs(normal[index]))

    A = (project(a, axis), project(b, axis), project(c, axis))
    B = (project(d, axis), project(e, axis), project(f, axis))

    def orientation_sign(a, b, c) -> int:
        term1 = (b[0] - a[0]) * (c[1] - a[1])
        term2 = (b[1] - a[1]) * (c[0] - a[0])
        value = term1 - term2
        error_bound = 16.0 * float(np.finfo(np.float64).eps) * (
            abs(term1) + abs(term2)
        )
        if abs(value) > error_bound:
            return 1 if value > 0.0 else -1
        av = [Fraction(float(value)) for value in a]
        bv = [Fraction(float(value)) for value in b]
        cv = [Fraction(float(value)) for value in c]
        exact = (bv[0] - av[0]) * (cv[1] - av[1]) - (bv[1] - av[1]) * (
            cv[0] - av[0]
        )
        if exact > 0:
            return 1
        if exact < 0:
            return -1
        return 0

    def point_in_tri(p: Tuple[float, float], tri) -> bool:
        a0, b0, c0 = tri
        s0 = orientation_sign(a0, c0, p)
        s1 = orientation_sign(b0, a0, p)
        s2 = orientation_sign(c0, b0, p)
        return (s0 >= 0 and s1 >= 0 and s2 >= 0) or (s0 <= 0 and s1 <= 0 and s2 <= 0)

    def seg_intersect(p0, p1, q0, q1) -> bool:
        if (
            max(p0[0], p1[0]) < min(q0[0], q1[0])
            or max(q0[0], q1[0]) < min(p0[0], p1[0])
            or max(p0[1], p1[1]) < min(q0[1], q1[1])
            or max(q0[1], q1[1]) < min(p0[1], p1[1])
        ):
            return False

        def on_segment(a, b, p) -> bool:
            return (
                min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
            )

        o1 = orientation_sign(p0, p1, q0)
        o2 = orientation_sign(p0, p1, q1)
        o3 = orientation_sign(q0, q1, p0)
        o4 = orientation_sign(q0, q1, p1)
        if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
            (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
        ):
            return True
        return (
            (o1 == 0 and on_segment(p0, p1, q0))
            or (o2 == 0 and on_segment(p0, p1, q1))
            or (o3 == 0 and on_segment(q0, q1, p0))
            or (o4 == 0 and on_segment(q0, q1, p1))
        )

    for i in range(3):
        for j in range(3):
            if seg_intersect(A[i], A[(i + 1) % 3], B[j], B[(j + 1) % 3]):
                return True

    if point_in_tri(A[0], B) or point_in_tri(B[0], A):
        return True
    return False


def _same_side(distances) -> bool:
    return all(value > 0 for value in distances) or all(
        value < 0 for value in distances
    )


def _plane_distances(normal, origin, points) -> List[float]:
    return [float(np.dot(normal, point - origin)) for point in points]


def _normal_error_bound(a, b, c) -> np.ndarray:
    """Per-component sound error bound on the float64 cross product.

    Scalar float arithmetic evaluates exactly the same expressions (in the
    same order) as the vectorised derivation, bit-identically, without numpy
    call overhead on the hot path.
    """
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    eps = _EPS
    ab0, ab1, ab2 = b0 - a0, b1 - a1, b2 - a2
    ac0, ac1, ac2 = c0 - a0, c1 - a1, c2 - a2
    ae0 = 2.0 * eps * (abs(a0) + abs(b0))
    ae1 = 2.0 * eps * (abs(a1) + abs(b1))
    ae2 = 2.0 * eps * (abs(a2) + abs(b2))
    ce0 = 2.0 * eps * (abs(a0) + abs(c0))
    ce1 = 2.0 * eps * (abs(a1) + abs(c1))
    ce2 = 2.0 * eps * (abs(a2) + abs(c2))
    # Component i uses (first, second) = ((1, 2), (2, 0), (0, 1)):
    # n_i = ab[first] * ac[second] - ab[second] * ac[first].
    pq0 = abs(ac2) * ae1 + abs(ab1) * ce2 + ae1 * ce2 + eps * abs(ab1 * ac2)
    rs0 = abs(ac1) * ae2 + abs(ab2) * ce1 + ae2 * ce1 + eps * abs(ab2 * ac1)
    pq1 = abs(ac0) * ae2 + abs(ab2) * ce0 + ae2 * ce0 + eps * abs(ab2 * ac0)
    rs1 = abs(ac2) * ae0 + abs(ab0) * ce2 + ae0 * ce2 + eps * abs(ab0 * ac2)
    pq2 = abs(ac1) * ae0 + abs(ab0) * ce1 + ae0 * ce1 + eps * abs(ab0 * ac1)
    rs2 = abs(ac0) * ae1 + abs(ab1) * ce0 + ae1 * ce0 + eps * abs(ab1 * ac0)
    return np.array(
        [
            64.0 * (pq0 + rs0) + _SUBNORMAL_FLOOR,
            64.0 * (pq1 + rs1) + _SUBNORMAL_FLOOR,
            64.0 * (pq2 + rs2) + _SUBNORMAL_FLOOR,
        ],
        dtype=np.float64,
    )


def _plane_side_unreliable(
    normal, normal_error, origin, points, distances
) -> bool:
    """True if any plane distance is too close to zero to trust its sign."""
    error_factor = 64.0 * float(np.finfo(np.float64).eps)
    offsets = np.asarray(points, dtype=np.float64) - origin
    scale = np.sum(np.abs(normal * offsets), axis=1)
    normal_uncertainty = np.sum(normal_error * np.abs(offsets), axis=1)
    bound = error_factor * scale + normal_uncertainty + _SUBNORMAL_FLOOR
    dist = np.abs(np.asarray(distances, dtype=np.float64))
    return bool(np.any(~np.isfinite(dist) | ~np.isfinite(bound) | (dist <= bound)))


def _plane_distance_provably_nonzero(
    normal, normal_error, origin, points, distances
) -> bool:
    """True if at least one plane distance is provably nonzero.

    Sound for proving non-coplanarity even when other points lie exactly on
    the plane (adjacent triangles share vertices): one finite distance farther
    from zero than its finite error bound (including the subnormal floor)
    cannot be exactly zero.
    """
    error_factor = 64.0 * float(np.finfo(np.float64).eps)
    offsets = np.asarray(points, dtype=np.float64) - origin
    scale = np.sum(np.abs(normal * offsets), axis=1)
    normal_uncertainty = np.sum(normal_error * np.abs(offsets), axis=1)
    bound = error_factor * scale + normal_uncertainty + _SUBNORMAL_FLOOR
    dist = np.abs(np.asarray(distances, dtype=np.float64))
    return bool(np.any(np.isfinite(dist) & np.isfinite(bound) & (dist > bound)))


def _exact_plane_distances(a, b, c, points) -> List[Fraction]:
    av = [Fraction(float(value)) for value in a]
    bv = [Fraction(float(value)) for value in b]
    cv = [Fraction(float(value)) for value in c]
    ab = [bv[index] - av[index] for index in range(3)]
    ac = [cv[index] - av[index] for index in range(3)]
    normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ]
    distances = []
    for point in points:
        pv = [Fraction(float(value)) for value in point]
        offset = [pv[index] - av[index] for index in range(3)]
        distances.append(sum(normal[index] * offset[index] for index in range(3)))
    return distances


def _exact_normal(a, b, c) -> List[Fraction]:
    av = [Fraction(float(value)) for value in a]
    bv = [Fraction(float(value)) for value in b]
    cv = [Fraction(float(value)) for value in c]
    ab = [bv[index] - av[index] for index in range(3)]
    ac = [cv[index] - av[index] for index in range(3)]
    return [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ]


def _exact_tri_tri_intersect(a, b, c, d, e, f) -> bool:
    first = (a, b, c)
    second = (d, e, f)
    du = _exact_plane_distances(a, b, c, second)
    dv = _exact_plane_distances(d, e, f, first)
    if _same_side(du) or _same_side(dv):
        return False
    if all(value == 0 for value in du) or all(value == 0 for value in dv):
        return _tri_tri_coplanar(a, b, c, d, e, f)

    n1 = _exact_normal(a, b, c)
    n2 = _exact_normal(d, e, f)
    direction = [
        n1[1] * n2[2] - n1[2] * n2[1],
        n1[2] * n2[0] - n1[0] * n2[2],
        n1[0] * n2[1] - n1[1] * n2[0],
    ]
    axis = max(range(3), key=lambda index: abs(direction[index]))

    def interval(vertices, distances):
        values = []
        for first_index, second_index in ((0, 1), (1, 2), (2, 0)):
            w0 = distances[first_index]
            w1 = distances[second_index]
            p0 = Fraction(float(vertices[first_index][axis]))
            p1 = Fraction(float(vertices[second_index][axis]))
            if w0 == 0:
                values.append(p0)
            if (w0 < 0 and w1 > 0) or (w0 > 0 and w1 < 0):
                values.append(p0 + (p1 - p0) * (-w0) / (w1 - w0))
            if w1 == 0:
                values.append(p1)
        if not values:
            return None
        return min(values), max(values)

    first_interval = interval(first, dv)
    second_interval = interval(second, du)
    if first_interval is None or second_interval is None:
        return False
    return max(first_interval[0], second_interval[0]) <= min(
        first_interval[1], second_interval[1]
    )


def tri_tri_intersect(
    a: Vector3, b: Vector3, c: Vector3, d: Vector3, e: Vector3, f: Vector3
) -> bool:
    """Exact triangle-triangle intersection test (Möller 1997).

    Returns ``True`` if the two closed triangles share any point, including
    coplanar overlap and touching at an edge or vertex. Conservative fast
    filters run first: an exact axis-aligned box separation, exact shared-
    vertex acceptance (closed triangles sharing a vertex always intersect),
    then reliable float64 same-side plane tests with sound error margins.
    Every pair that survives them uses exact rational plane and interval
    predicates with no intersection epsilon, so the boolean is always the
    exact answer.
    """
    if _aabb_disjoint_points((a, b, c), (d, e, f)):
        return False
    if _shares_vertex(a, b, c, d, e, f):
        return True
    first = (a, b, c)
    second = (d, e, f)
    n1 = _cross3(b - a, c - a)
    du = _plane_distances(n1, a, second)
    if _same_side(du) and not _plane_side_unreliable(
        n1, _normal_error_bound(a, b, c), a, second, du
    ):
        return False
    n2 = _cross3(e - d, f - d)
    dv = _plane_distances(n2, d, first)
    if _same_side(dv) and not _plane_side_unreliable(
        n2, _normal_error_bound(d, e, f), d, first, dv
    ):
        return False
    return _exact_tri_tri_intersect(a, b, c, d, e, f)


def segment_triangle_intersect(
    p0: Vector3, p1: Vector3, a: Vector3, b: Vector3, c: Vector3
) -> Optional[np.ndarray]:
    """Intersection point of the closed segment ``p0 -> p1`` with triangle
    ``abc``, or ``None``.

    Möller-Trumbore with ``t`` in ``[0, 1]``. A segment parallel to the
    triangle plane to within float64 reliability (``|det|`` at or below
    ``1e-12`` relative to ``‖direction‖ · ‖normal‖``) has no well-defined
    piercing point and returns ``None``; coplanar overlap is decided by the
    area test in :func:`adjacent_tri_tri_improper`. The guard is purely
    relative — the determinant scales as the cube of the mesh scale here
    (the direction is the segment vector, not a unit ray), so an absolute
    guard would silently disable the test on small meshes. Without the
    relative guard, a near-parallel segment through a shared vertex
    amplifies representation noise into a spurious interior hit.
    """
    direction = p1 - p0
    edge1 = b - a
    edge2 = c - a
    pvec = np.cross(direction, edge2)
    det = float(np.dot(edge1, pvec))
    scale = float(np.linalg.norm(direction)) * float(
        np.linalg.norm(np.cross(edge1, edge2))
    )
    if abs(det) <= 1e-12 * scale:
        return None
    inv_det = 1.0 / det
    tvec = p0 - a
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < 0.0 or u > 1.0:
        return None
    qvec = np.cross(tvec, edge1)
    v = float(np.dot(direction, qvec)) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None
    t = float(np.dot(edge2, qvec)) * inv_det
    if t < 0.0 or t > 1.0:
        return None
    return p0 + t * direction


def _coplanar_overlap_area(
    a: Vector3, b: Vector3, c: Vector3, d: Vector3, e: Vector3, f: Vector3
) -> float:
    """Area of the 2D overlap of two coplanar triangles.

    Projects onto the axis-aligned plane that maximises the triangle area,
    clips triangle ``abc`` against the half-planes of ``def``
    (Sutherland-Hodgman) in exact rational arithmetic, and returns the exact
    shoelace area of the overlap polygon. The shared simplex has zero area, so any
    positive overlap is intersection beyond it.
    """
    normal = _exact_normal(a, b, c)
    axis = max(range(3), key=lambda index: abs(normal[index]))
    ax = [i for i in range(3) if i != axis]

    def proj(p: Vector3) -> Tuple[Fraction, Fraction]:
        return (Fraction(float(p[ax[0]])), Fraction(float(p[ax[1]])))

    A = [proj(a), proj(b), proj(c)]
    B = [proj(d), proj(e), proj(f)]
    origin = A[0]
    A = [(point[0] - origin[0], point[1] - origin[1]) for point in A]
    B = [(point[0] - origin[0], point[1] - origin[1]) for point in B]

    def signed_area(poly) -> float:
        return Fraction(1, 2) * sum(
            poly[i][0] * poly[(i + 1) % len(poly)][1]
            - poly[(i + 1) % len(poly)][0] * poly[i][1]
            for i in range(len(poly))
        )

    if signed_area(B) < 0.0:
        B = B[::-1]

    def clip(poly, q0, q1):
        def side(pt):
            return (q1[0] - q0[0]) * (pt[1] - q0[1]) - (q1[1] - q0[1]) * (pt[0] - q0[0])

        out = []
        for i in range(len(poly)):
            s = poly[i]
            t = poly[(i + 1) % len(poly)]
            ss, ts = side(s), side(t)
            if ss >= 0.0:
                out.append(s)
                if ts < 0.0:
                    w = ss / (ss - ts)
                    out.append((s[0] + w * (t[0] - s[0]), s[1] + w * (t[1] - s[1])))
            elif ts >= 0.0:
                w = ss / (ss - ts)
                out.append((s[0] + w * (t[0] - s[0]), s[1] + w * (t[1] - s[1])))
        return out

    poly = A
    for i in range(3):
        poly = clip(poly, B[i], B[(i + 1) % 3])
        if len(poly) < 3:
            return Fraction(0)
    return abs(signed_area(poly))


def _exact_segment_triangle_beyond_shared(p0, p1, a, b, c, shared_vertex) -> bool:
    # Sound fast filters: a segment whose box is strictly separated from the
    # triangle's box, or whose endpoints lie provably on one side of the
    # triangle's plane, cannot pierce the triangle at all.
    for axis in range(3):
        s_lo = min(p0[axis], p1[axis])
        s_hi = max(p0[axis], p1[axis])
        t_lo = min(a[axis], b[axis], c[axis])
        t_hi = max(a[axis], b[axis], c[axis])
        if s_hi < t_lo or t_hi < s_lo:
            return False
    nf = _cross3(b - a, c - a)
    df = _plane_distances(nf, a, (p0, p1))
    if _same_side(df) and not _plane_side_unreliable(
        nf, _normal_error_bound(a, b, c), a, (p0, p1), df
    ):
        return False
    points = [
        [Fraction(float(value)) for value in point]
        for point in (p0, p1, a, b, c, shared_vertex)
    ]
    p0v, p1v, av, bv, cv, shared = points

    def subtract(first, second):
        return [first[index] - second[index] for index in range(3)]

    def dot(first, second):
        return sum(first[index] * second[index] for index in range(3))

    def cross(first, second):
        return [
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0],
        ]

    direction = subtract(p1v, p0v)
    ab = subtract(bv, av)
    ac = subtract(cv, av)
    pvec = cross(direction, ac)
    determinant = dot(ab, pvec)
    if determinant != 0:
        tvec = subtract(p0v, av)
        u = dot(tvec, pvec) / determinant
        qvec = cross(tvec, ab)
        v = dot(direction, qvec) / determinant
        t = dot(ac, qvec) / determinant
        if 0 <= t <= 1 and 0 <= u <= 1 and v >= 0 and u + v <= 1:
            hit = [p0v[index] + t * direction[index] for index in range(3)]
            return hit != shared
        return False

    normal = cross(ab, ac)
    if dot(normal, subtract(p0v, av)) != 0 or dot(normal, subtract(p1v, av)) != 0:
        return False
    axis = max(range(3), key=lambda index: abs(normal[index]))
    axes = [index for index in range(3) if index != axis]

    def project(point):
        return (point[axes[0]], point[axes[1]])

    segment = (project(p0v), project(p1v))
    triangle = (project(av), project(bv), project(cv))
    shared_2d = project(shared)

    def orientation(first, second, third):
        return (second[0] - first[0]) * (third[1] - first[1]) - (
            second[1] - first[1]
        ) * (third[0] - first[0])

    def point_in_triangle(point):
        signs = [
            orientation(triangle[index], triangle[(index + 1) % 3], point)
            for index in range(3)
        ]
        return all(value >= 0 for value in signs) or all(value <= 0 for value in signs)

    for point in segment:
        if point != shared_2d and point_in_triangle(point):
            return True

    def on_segment(first, second, point):
        return (
            orientation(first, second, point) == 0
            and min(first[0], second[0]) <= point[0] <= max(first[0], second[0])
            and min(first[1], second[1]) <= point[1] <= max(first[1], second[1])
        )

    for index in range(3):
        q0 = triangle[index]
        q1 = triangle[(index + 1) % 3]
        p0_2d, p1_2d = segment
        first_direction = (p1_2d[0] - p0_2d[0], p1_2d[1] - p0_2d[1])
        second_direction = (q1[0] - q0[0], q1[1] - q0[1])
        denominator = (
            first_direction[0] * second_direction[1]
            - first_direction[1] * second_direction[0]
        )
        if denominator != 0:
            offset = (q0[0] - p0_2d[0], q0[1] - p0_2d[1])
            t = (
                offset[0] * second_direction[1]
                - offset[1] * second_direction[0]
            ) / denominator
            u = (
                offset[0] * first_direction[1]
                - offset[1] * first_direction[0]
            ) / denominator
            if 0 <= t <= 1 and 0 <= u <= 1:
                hit = (
                    p0_2d[0] + t * first_direction[0],
                    p0_2d[1] + t * first_direction[1],
                )
                if hit != shared_2d:
                    return True
        else:
            for point in segment:
                if point != shared_2d and on_segment(q0, q1, point):
                    return True
            for point in (q0, q1):
                if point != shared_2d and on_segment(p0_2d, p1_2d, point):
                    return True
    return False


def _coplanar_overlap_beyond_shared_vertex(
    a, b, c, d, e, f, shared_vertex
) -> bool:
    normal = _exact_normal(a, b, c)
    axis = max(range(3), key=lambda index: abs(normal[index]))
    axes = [index for index in range(3) if index != axis]

    def project(point):
        return (
            Fraction(float(point[axes[0]])),
            Fraction(float(point[axes[1]])),
        )

    first = (project(a), project(b), project(c))
    second = (project(d), project(e), project(f))
    shared = project(shared_vertex)

    def orientation(p0, p1, p2):
        return (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (
            p2[0] - p0[0]
        )

    def on_segment(p0, p1, point):
        return (
            orientation(p0, p1, point) == 0
            and min(p0[0], p1[0]) <= point[0] <= max(p0[0], p1[0])
            and min(p0[1], p1[1]) <= point[1] <= max(p0[1], p1[1])
        )

    for first_index in range(3):
        p0 = first[first_index]
        p1 = first[(first_index + 1) % 3]
        for second_index in range(3):
            q0 = second[second_index]
            q1 = second[(second_index + 1) % 3]
            first_direction = (p1[0] - p0[0], p1[1] - p0[1])
            second_direction = (q1[0] - q0[0], q1[1] - q0[1])
            denominator = (
                first_direction[0] * second_direction[1]
                - first_direction[1] * second_direction[0]
            )
            if denominator != 0:
                offset = (q0[0] - p0[0], q0[1] - p0[1])
                t = (
                    offset[0] * second_direction[1]
                    - offset[1] * second_direction[0]
                ) / denominator
                u = (
                    offset[0] * first_direction[1]
                    - offset[1] * first_direction[0]
                ) / denominator
                if 0 <= t <= 1 and 0 <= u <= 1:
                    point = (
                        p0[0] + t * first_direction[0],
                        p0[1] + t * first_direction[1],
                    )
                    if point != shared:
                        return True
            else:
                for point in (p0, p1):
                    if point != shared and on_segment(q0, q1, point):
                        return True
                for point in (q0, q1):
                    if point != shared and on_segment(p0, p1, point):
                        return True
    return False


def adjacent_tri_tri_improper(
    a: Vector3,
    b: Vector3,
    c: Vector3,
    d: Vector3,
    e: Vector3,
    f: Vector3,
    n_shared: int,
    shared_vertex: Optional[Vector3] = None,
) -> bool:
    """Intersection test for triangles sharing ``n_shared`` vertices (1 or 2).

    Returns ``True`` iff the intersection extends **beyond the shared
    simplex** (the shared vertex or edge). Sharing a simplex is not by itself
    an intersection: valid manifold neighbours touch exactly there.

    * Coplanar pair: improper iff the 2D overlap has positive area or, for a
      shared vertex, includes a segment beyond that vertex.
    * Non-coplanar pair sharing an edge: the intersection lies on the line of
      the shared edge, and each triangle meets that line exactly in the shared
      edge — always proper.
    * Non-coplanar pair sharing one vertex: improper iff any edge of one
      triangle meets the other triangle at a point other than the shared
      vertex (the far endpoint of any intersection segment beyond the vertex
      lies on such an edge).

    Numerical contract: exact coplanarity is decided by exact plane distances;
    near-coplanarity uses relative ``sin <= 1e-12``. Non-coplanar segment
    piercings use exact rational arithmetic. A sound float64 pre-filter skips
    the exact coplanarity test when the pair is provably non-coplanar (at
    least one plane distance farther from zero than its error bound);
    borderline pairs still use the exact decision.
    """
    n1_fast = _cross3(b - a, c - a)
    du_fast = _plane_distances(n1_fast, a, (d, e, f))
    provably_noncoplanar = _plane_distance_provably_nonzero(
        n1_fast, _normal_error_bound(a, b, c), a, (d, e, f), du_fast
    )
    if provably_noncoplanar:
        if n_shared >= 2:
            return False
    elif all(
        value == 0 for value in _exact_plane_distances(a, b, c, (d, e, f))
    ):
        axis = max(range(3), key=lambda index: abs(n1_fast[index]))
        if n_shared >= 2:
            if _coplanar_shared_edge_proper(a, b, c, d, e, f, axis):
                return False
        elif shared_vertex is not None and _coplanar_shared_vertex_proper(
            a, b, c, d, e, f, shared_vertex, axis
        ):
            return False
        area = _coplanar_overlap_area(a, b, c, d, e, f)
        if area > 0.0:
            return True
        return bool(
            n_shared == 1
            and shared_vertex is not None
            and _coplanar_overlap_beyond_shared_vertex(
                a, b, c, d, e, f, shared_vertex
            )
        )
    if n_shared >= 2:
        return False
    n1 = n1_fast
    n2 = _cross3(e - d, f - d)
    l1 = float(np.linalg.norm(n1))
    l2 = float(np.linalg.norm(n2))
    sin_angle = float(np.linalg.norm(_cross3(n1, n2))) / (l1 * l2)
    if sin_angle <= 1e-12:
        area = _coplanar_overlap_area(a, b, c, d, e, f)
        if area > 1e-12 * 0.5 * max(l1, l2):
            return True
    # The common line cuts each triangle in a segment starting at the
    # shared vertex. Any overlap ends on at least one opposite edge.
    first = (a, b, c)
    second = (d, e, f)
    for triangle, other in ((first, second), (second, first)):
        p0, p1 = (v for v in triangle if not np.array_equal(v, shared_vertex))
        if _exact_segment_triangle_beyond_shared(
            p0, p1, *other, shared_vertex
        ):
            return True
    return False


@dataclass
class BVHNode:
    lo: np.ndarray  # lower corner of AABB (3,)
    hi: np.ndarray  # upper corner of AABB (3,)
    left: Optional["BVHNode"] = None
    right: Optional["BVHNode"] = None
    triangles: Optional[np.ndarray] = None  # int32 array of triangle indices


class BVH:
    """A deterministic bounding-volume hierarchy over triangle centroids.

    Split by the centroid median along the longest AABB axis. Used for
    nearest-triangle queries, ray traversal, and broad-phase triangle-pair
    candidate search.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=FLOAT64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self._tris = self.faces
        self._centroids = self.vertices[self.faces].mean(axis=1)
        self._lo = self.vertices[self.faces].min(axis=1)
        self._hi = self.vertices[self.faces].max(axis=1)
        self._lo_list = self._lo.tolist()
        self._hi_list = self._hi.tolist()
        self.root = self._build(np.arange(len(self.faces), dtype=np.int64))

    def _build(self, tri_ids: np.ndarray) -> BVHNode:
        lo = self._lo[tri_ids].min(axis=0)
        hi = self._hi[tri_ids].max(axis=0)
        if len(tri_ids) <= 4:
            return BVHNode(lo, hi, triangles=tri_ids)
        extent = hi - lo
        axis = int(np.argmax(extent))
        order = np.argsort(self._centroids[tri_ids, axis], kind="stable")
        tri_ids = tri_ids[order]
        mid = len(tri_ids) // 2
        left = self._build(tri_ids[:mid])
        right = self._build(tri_ids[mid:])
        return BVHNode(lo, hi, left=left, right=right)

    def nearest(self, p: Vector3) -> Tuple[int, float, np.ndarray]:
        """Return ``(face_index, dist2, closest_point)`` for the nearest face.

        Traversal order, strict-improvement tie-breaking, and the exact
        refinement trigger are unchanged. A conservative per-triangle box
        lower bound skips triangles that provably cannot improve the current
        best, in both the float64 pass and the exact refinement pass.
        """
        best_fi = -1
        best_d2 = np.inf
        best_q = None
        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        lo_list = self._lo_list
        hi_list = self._hi_list

        def tri_lower_bound(t: int) -> float:
            lo = lo_list[t]
            hi = hi_list[t]
            dx = lo[0] - px if px < lo[0] else (px - hi[0] if px > hi[0] else 0.0)
            dy = lo[1] - py if py < lo[1] else (py - hi[1] if py > hi[1] else 0.0)
            dz = lo[2] - pz if pz < lo[2] else (pz - hi[2] if pz > hi[2] else 0.0)
            d2 = dx * dx + dy * dy + dz * dz
            return d2 - (_LB_REL * d2 + _LB_ABS)

        def visit(node: Optional[BVHNode]) -> None:
            nonlocal best_fi, best_d2, best_q
            if node is None:
                return
            d2 = _aabb_sq_distance(p, node.lo, node.hi)
            if d2 >= best_d2:
                return
            if node.triangles is not None:
                for t in node.triangles:
                    if tri_lower_bound(t) >= best_d2:
                        continue
                    a = self.vertices[self.faces[t, 0]]
                    b = self.vertices[self.faces[t, 1]]
                    c = self.vertices[self.faces[t, 2]]
                    q, dist2 = point_triangle_closest(p, a, b, c)
                    if dist2 < best_d2:
                        best_fi = t
                        best_d2 = dist2
                        best_q = q
            else:
                dl = _aabb_sq_distance(p, node.left.lo, node.left.hi)
                dr = _aabb_sq_distance(p, node.right.lo, node.right.hi)
                if dl <= dr:
                    visit(node.left)
                    visit(node.right)
                else:
                    visit(node.right)
                    visit(node.left)

        visit(self.root)
        extent = self.root.hi - self.root.lo
        mesh_scale = float(np.dot(extent, extent))
        if best_fi >= 0 and best_d2 <= 1e-6 * mesh_scale:
            a = self.vertices[self.faces[best_fi, 0]]
            b = self.vertices[self.faces[best_fi, 1]]
            c = self.vertices[self.faces[best_fi, 2]]
            best_q, best_d2 = _exact_point_triangle_closest(p, a, b, c)

            def visit_exact(node: Optional[BVHNode]) -> None:
                nonlocal best_fi, best_d2, best_q
                # A zero best distance cannot be strictly improved (squared
                # distances are non-negative), so the traversal is a no-op.
                if (
                    node is None
                    or best_d2 == 0.0
                    or _aabb_sq_distance(p, node.lo, node.hi) > best_d2
                ):
                    return
                if node.triangles is not None:
                    for t in node.triangles:
                        if tri_lower_bound(t) >= best_d2:
                            continue
                        a = self.vertices[self.faces[t, 0]]
                        b = self.vertices[self.faces[t, 1]]
                        c = self.vertices[self.faces[t, 2]]
                        q, dist2 = _exact_point_triangle_closest(p, a, b, c)
                        if dist2 < best_d2:
                            best_fi = t
                            best_d2 = dist2
                            best_q = q
                    return
                dl = _aabb_sq_distance(p, node.left.lo, node.left.hi)
                dr = _aabb_sq_distance(p, node.right.lo, node.right.hi)
                if dl <= dr:
                    visit_exact(node.left)
                    visit_exact(node.right)
                else:
                    visit_exact(node.right)
                    visit_exact(node.left)

            visit_exact(self.root)
        return best_fi, float(best_d2), best_q

    def ray_crossings(self, origin: Vector3, direction: Vector3) -> List[float]:
        """Ray parameter ``t`` values of every triangle the ray crosses (t > 0)."""
        hits: List[float] = []

        def visit(node: Optional[BVHNode]) -> None:
            if node is None:
                return
            if _aabb_ray_interval(origin, direction, node.lo, node.hi) is None:
                return
            if node.triangles is not None:
                for t in node.triangles:
                    a = self.vertices[self.faces[t, 0]]
                    b = self.vertices[self.faces[t, 1]]
                    c = self.vertices[self.faces[t, 2]]
                    tv = ray_triangle_intersect(origin, direction, a, b, c)
                    if tv is not None and tv > 0.0:
                        hits.append(tv)
            else:
                visit(node.left)
                visit(node.right)

        visit(self.root)
        return hits


def _aabb_sq_distance(p: Vector3, lo: Vector3, hi: Vector3) -> float:
    q = np.clip(p, lo, hi)
    d = p - q
    return float(np.dot(d, d))


def candidate_triangle_pairs(bvh_a: BVH, bvh_b: BVH) -> List[Tuple[int, int]]:
    """Broad-phase candidate pairs whose AABBs overlap, across two meshes.

    Node-level overlap is followed by a per-triangle box overlap test, so
    pairs whose triangle boxes are strictly separated never reach the exact
    narrow phase. Box bounds are exact min/max of the vertex coordinates and
    the overlap test is pure comparison, so no intersecting pair is dropped.
    """
    pairs: List[Tuple[int, int]] = []
    lo_a, hi_a = bvh_a._lo_list, bvh_a._hi_list
    lo_b, hi_b = bvh_b._lo_list, bvh_b._hi_list

    def traverse(na: Optional[BVHNode], nb: Optional[BVHNode]) -> None:
        if na is None or nb is None:
            return
        if not _aabb_overlap(na.lo, na.hi, nb.lo, nb.hi):
            return
        if na.triangles is not None and nb.triangles is not None:
            for ti in na.triangles:
                la, ha = lo_a[ti], hi_a[ti]
                for tj in nb.triangles:
                    lb, hb = lo_b[tj], hi_b[tj]
                    if (
                        la[0] <= hb[0] and lb[0] <= ha[0]
                        and la[1] <= hb[1] and lb[1] <= ha[1]
                        and la[2] <= hb[2] and lb[2] <= ha[2]
                    ):
                        pairs.append((int(ti), int(tj)))
        elif na.triangles is not None:
            traverse(na, nb.left)
            traverse(na, nb.right)
        elif nb.triangles is not None:
            traverse(na.left, nb)
            traverse(na.right, nb)
        else:
            traverse(na.left, nb.left)
            traverse(na.left, nb.right)
            traverse(na.right, nb.left)
            traverse(na.right, nb.right)

    traverse(bvh_a.root, bvh_b.root)
    return pairs


def self_candidate_pairs(bvh: BVH) -> List[Tuple[int, int]]:
    """Broad-phase candidate pairs within one mesh (self-collision).

    Includes pairs inside a single leaf — two intersecting triangles can end
    up in the same leaf, so skipping them would miss small self-intersections.
    Every emitted pair passes the same exact per-triangle box overlap test as
    :func:`candidate_triangle_pairs`; strictly separated boxes never reach
    the narrow phase. Adjacent triangles share a vertex, so their boxes always
    overlap and no adjacent pair is ever filtered out.
    """
    pairs: List[Tuple[int, int]] = []
    lo_list, hi_list = bvh._lo_list, bvh._hi_list

    def boxes_overlap(i: int, j: int) -> bool:
        li, hi = lo_list[i], hi_list[i]
        lj, hj = lo_list[j], hi_list[j]
        return (
            li[0] <= hj[0] and lj[0] <= hi[0]
            and li[1] <= hj[1] and lj[1] <= hi[1]
            and li[2] <= hj[2] and lj[2] <= hi[2]
        )

    def traverse(node: Optional[BVHNode]) -> None:
        if node is None:
            return
        if node.triangles is not None:
            ids = node.triangles
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if boxes_overlap(ids[a], ids[b]):
                        pairs.append((int(ids[a]), int(ids[b])))
            return
        traverse(node.left)
        traverse(node.right)
        _leaf_pairs(node.left, node.right)

    def _leaf_pairs(na: Optional[BVHNode], nb: Optional[BVHNode]) -> None:
        if na is None or nb is None:
            return
        if not _aabb_overlap(na.lo, na.hi, nb.lo, nb.hi):
            return
        if na.triangles is not None and nb.triangles is not None:
            for ti in na.triangles:
                for tj in nb.triangles:
                    if boxes_overlap(ti, tj):
                        pairs.append((int(ti), int(tj)))
        elif na.triangles is not None:
            _leaf_pairs(na, nb.left)
            _leaf_pairs(na, nb.right)
        elif nb.triangles is not None:
            _leaf_pairs(na.left, nb)
            _leaf_pairs(na.right, nb)
        else:
            _leaf_pairs(na.left, nb.left)
            _leaf_pairs(na.left, nb.right)
            _leaf_pairs(na.right, nb.left)
            _leaf_pairs(na.right, nb.right)

    traverse(bvh.root)
    return pairs


def _aabb_overlap(
    lo1: Vector3, hi1: Vector3, lo2: Vector3, hi2: Vector3
) -> bool:
    # Pure comparisons: identical decision to the vectorised form, without
    # numpy call overhead on the hot traversal path.
    return bool(
        lo1[0] <= hi2[0] and lo2[0] <= hi1[0]
        and lo1[1] <= hi2[1] and lo2[1] <= hi1[1]
        and lo1[2] <= hi2[2] and lo2[2] <= hi1[2]
    )


def _aabb_ray_interval(
    origin: Vector3, direction: Vector3, lo: Vector3, hi: Vector3
):
    """Slab-method ray/AABB intersection interval, or ``None`` if no hit."""
    tmin = -np.inf
    tmax = np.inf
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < lo[i] or origin[i] > hi[i]:
                return None
        else:
            inv = 1.0 / direction[i]
            t1 = (lo[i] - origin[i]) * inv
            t2 = (hi[i] - origin[i]) * inv
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
            if tmin > tmax:
                return None
    if tmax < 0.0:
        return None
    return (tmin, tmax)
