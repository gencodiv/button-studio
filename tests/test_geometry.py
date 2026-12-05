import numpy as np

from button_studio.analytic import make_sphere
from button_studio.geometry import (
    BVH,
    barycentric_coords,
    point_triangle_closest,
    ray_triangle_intersect,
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
