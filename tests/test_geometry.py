import numpy as np
import pytest

from button_studio.analytic import make_sphere
from button_studio.geometry import (
    BVH,
    adjacent_tri_tri_improper,
    barycentric_coords,
    point_triangle_closest,
    ray_triangle_intersect,
    segment_triangle_intersect,
    tri_tri_intersect,
)


def test_point_triangle_closest_interior():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    q, d2 = point_triangle_closest(np.array([0.2, 0.2, 1.0]), a, b, c)
    assert np.allclose(q, [0.2, 0.2, 0.0])
    assert abs(d2 - 1.0) < 1e-12


def test_point_triangle_closest_vertex():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    q, d2 = point_triangle_closest(np.array([-1.0, -1.0, 0.0]), a, b, c)
    assert np.allclose(q, [0.0, 0.0, 0.0])
    assert abs(d2 - 2.0) < 1e-12


def test_point_triangle_closest_edge():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([2.0, 0.0, 0.0])
    c = np.array([0.0, 0.0, 0.0])  # degenerate guard only exercised elsewhere
    # Non-degenerate case: closest to the edge (1,0,0)-(0,1,0) from (0.5,0.5,1).
    a2 = np.array([0.0, 0.0, 0.0])
    b2 = np.array([1.0, 0.0, 0.0])
    c2 = np.array([0.0, 1.0, 0.0])
    q, d2 = point_triangle_closest(np.array([2.0, 0.5, 0.0]), a2, b2, c2)
    # Closest point lies on the hypotenuse (1,0,0)-(0,1,0).
    assert abs(q[2]) < 1e-12
    assert 0.0 <= q[0] <= 1.0 and 0.0 <= q[1] <= 1.0
    assert abs(q[0] + q[1] - 1.0) < 1e-9


def test_barycentric():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    bary = barycentric_coords(np.array([0.25, 0.25, 0.0]), a, b, c)
    assert np.allclose(bary, [0.5, 0.25, 0.25], atol=1e-12)


def test_ray_triangle_hit():
    origin = np.array([0.2, 0.2, -1.0])
    direction = np.array([0.0, 0.0, 1.0])
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    t = ray_triangle_intersect(origin, direction, a, b, c)
    assert t is not None and abs(t - 1.0) < 1e-9


def test_ray_triangle_miss():
    origin = np.array([5.0, 5.0, -1.0])
    direction = np.array([0.0, 0.0, 1.0])
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert ray_triangle_intersect(origin, direction, a, b, c) is None


def test_tri_tri_crossing():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([0.2, 0.2, -0.5])
    e = np.array([0.2, 0.2, 0.5])
    f = np.array([0.8, 0.2, 0.0])
    assert tri_tri_intersect(a, b, c, d, e, f) is True


def test_tri_tri_disjoint():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([2.0, 2.0, 0.0])
    e = np.array([3.0, 2.0, 0.0])
    f = np.array([2.0, 3.0, 0.0])
    assert tri_tri_intersect(a, b, c, d, e, f) is False


def test_tri_tri_coplanar_overlap():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([0.0, 0.0, 0.0])
    e = np.array([0.5, 0.0, 0.0])
    f = np.array([0.0, 0.5, 0.0])
    assert tri_tri_intersect(a, b, c, d, e, f) is True


def test_tri_tri_touching_vertex():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([1.0, 0.0, 0.0])
    e = np.array([2.0, 0.0, 0.0])
    f = np.array([1.0, 1.0, 0.0])
    assert tri_tri_intersect(a, b, c, d, e, f) is True


def test_adjacent_coplanar_neighbours_proper():
    # Two coplanar triangles sharing an edge on opposite sides (a box face):
    # the overlap is exactly the shared edge (zero area) -> proper.
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([1.0, 1.0, 0.0])
    d = np.array([0.0, 0.0, 0.0])
    e = np.array([1.0, 1.0, 0.0])
    f = np.array([0.0, 1.0, 0.0])
    assert adjacent_tri_tri_improper(a, b, c, d, e, f, 2) is False


def test_adjacent_coplanar_folded_overlap_improper():
    # Same shared edge, but the second triangle folds back over the first:
    # positive-area overlap beyond the shared edge -> improper.
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([1.0, 1.0, 0.0])
    d = np.array([0.0, 0.0, 0.0])
    e = np.array([1.0, 1.0, 0.0])
    f = np.array([0.8, 0.2, 0.0])
    assert adjacent_tri_tri_improper(a, b, c, d, e, f, 2) is True


def test_adjacent_shared_vertex_fan_proper():
    # Non-coplanar triangles sharing only a vertex, fanning apart: proper.
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([0.0, 0.0, 0.0])
    e = np.array([-1.0, 0.0, 0.0])
    f = np.array([0.0, 0.0, 1.0])
    assert adjacent_tri_tri_improper(a, b, c, d, e, f, 1, a) is False


def test_adjacent_shared_vertex_crossing_improper():
    # Review case: faces (1,2,3) and (0,2,4) of the folded bipyramid share
    # vertex 2 but cross at (0.5, 1.25, 0.25), interior to both.
    V = np.array(
        [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 2, 1)], dtype=np.float64
    )
    t1 = V[[1, 2, 3]]
    t2 = V[[0, 2, 4]]
    assert adjacent_tri_tri_improper(*t1, *t2, 1, V[2]) is True


def test_adjacent_shared_vertex_stored_near_tangent_contact_proper():
    # Stored regression geometry: mannequin garment faces (355, 357) at
    # +1 mm ease share vertex 226. The edge (355.0 -> 355.1) pierces the
    # opposite face exactly at the shared vertex with transversality
    # |det|/scale ~ 3e-8, well above the 1e-12 parallel guard; float64
    # reconstruction of that pierce point sits ~4e-11 m from the shared
    # vertex (rounding amplified by inverse transversality). That is contact
    # at the shared simplex, not a collision.
    sv = np.array([-0.12135436231124981, 0.6384180179615699, -0.03251610822249261])
    t1 = (
        np.array([-0.12525586886084208, 0.6065124179968049, -0.03356148326398237]),
        np.array([-0.12135436231124981, 0.6384180179615699, -0.03251610822249261]),
        np.array([-0.11607195512668717, 0.6384180179615699, -0.04807785123084496]),
    )
    t2 = (
        np.array([-0.12856494015469838, 0.6065124179968049, -0.01692518850653862]),
        np.array([-0.1245603627108813, 0.6384180179615699, -0.01639800558728504]),
        np.array([-0.12135436231124981, 0.6384180179615699, -0.03251610822249261]),
    )
    assert adjacent_tri_tri_improper(*t1, *t2, 1, sv) is False


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_adjacent_shared_vertex_near_tangent_contact_across_scales(scale):
    # t2 spans the plane z = 0.2; t1 touches that plane exactly at the shared
    # vertex via a near-tangent edge (transversality ~1e-9, above the 1e-12
    # parallel guard). Contact at the shared vertex, not a collision, and the
    # rounding-aware tolerance must keep it contact at any scale.
    s = np.array([0.4, 0.3, 0.2]) * scale
    t2 = (
        s,
        np.array([0.423, 0.282, 0.2]) * scale,
        np.array([0.389, 0.321, 0.2]) * scale,
    )
    t1 = (
        s,
        np.array([0.412, 0.293, 0.2 + 2.0e-11]) * scale,
        np.array([0.394, 0.311, 0.221]) * scale,
    )
    assert adjacent_tri_tri_improper(*t1, *t2, 1, s) is False


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_adjacent_shared_vertex_near_tangent_crossing_across_scales(scale):
    # Same family, but t1's second vertex sits 1e-4 (in mesh units) across
    # the plane: the far edge of t1 pierces t2 well beyond the rounding-aware
    # tolerance, so the pair is a genuine crossing at any scale.
    s = np.array([0.4, 0.3, 0.2]) * scale
    t2 = (
        s,
        np.array([0.423, 0.282, 0.2]) * scale,
        np.array([0.389, 0.321, 0.2]) * scale,
    )
    t1 = (
        s,
        np.array([0.412, 0.293, 0.2 - 1.0e-4]) * scale,
        np.array([0.394, 0.311, 0.221]) * scale,
    )
    assert adjacent_tri_tri_improper(*t1, *t2, 1, s) is True


def test_adjacent_coplanar_shared_vertex_overlap_improper():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([0.0, 0.0, 0.0])
    e = np.array([0.8, 0.2, 0.0])
    f = np.array([0.2, 0.8, 0.0])
    assert adjacent_tri_tri_improper(a, b, c, d, e, f, 1, a) is True


def test_segment_triangle_intersect():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    hit = segment_triangle_intersect(
        np.array([0.2, 0.2, -1.0]), np.array([0.2, 0.2, 1.0]), a, b, c
    )
    assert hit is not None and np.allclose(hit, [0.2, 0.2, 0.0], atol=1e-12)
    # Segment ending before the triangle: no hit.
    assert (
        segment_triangle_intersect(
            np.array([0.2, 0.2, -2.0]), np.array([0.2, 0.2, -1.0]), a, b, c
        )
        is None
    )
    # Hit exactly at a triangle vertex is returned (caller excludes it).
    hit = segment_triangle_intersect(
        np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), a, b, c
    )
    assert hit is not None and np.allclose(hit, a, atol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-11, 1e-12])
def test_segment_triangle_intersect_scale_invariant(scale):
    # The segment determinant scales as scale^3; the guard must be relative
    # so a genuine piercing is detected at any scale.
    a = np.array([0.0, 0.0, 0.0]) * scale
    b = np.array([1.0, 0.0, 0.0]) * scale
    c = np.array([0.0, 1.0, 0.0]) * scale
    hit = segment_triangle_intersect(
        np.array([0.2, 0.2, -1.0]) * scale, np.array([0.2, 0.2, 1.0]) * scale,
        a, b, c,
    )
    assert hit is not None
    assert np.allclose(hit / scale, [0.2, 0.2, 0.0], rtol=0.0, atol=1e-9)


def test_bvh_nearest_matches_brute_force():
    sphere = make_sphere(radius=1.0, n_phi=64, n_theta=32)
    bvh = BVH(sphere.vertices, sphere.faces)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.2, 1.2, size=(50, 3))
    for p in pts:
        fi, d2, q = bvh.nearest(p)
        # Brute force over all faces.
        best = np.inf
        for t in range(sphere.n_faces):
            a, b, c = sphere.face_vertices(t)
            _, dd = point_triangle_closest(p, a, b, c)
            best = min(best, dd)
        assert abs(d2 - best) < 1e-9
