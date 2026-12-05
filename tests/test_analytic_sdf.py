import numpy as np

from button_studio.analytic import box_sdf, make_box, make_sphere, sphere_sdf
from button_studio.mesh import validate_body
from button_studio.sdf import SignedDistanceField

#: Mesh-vs-analytic tolerance for a lat-long sphere at n_phi=128 / n_theta=64.
TOL_M = 5e-3  # 5 mm


def test_sphere_sdf_positive_contact_penetration():
    sphere = make_sphere(radius=1.0, n_phi=128, n_theta=64)
    sdf = SignedDistanceField(sphere)

    outside = sdf.signed_distance(np.array([1.05, 0.0, 0.0]), parity="always")
    inside = sdf.signed_distance(np.array([0.95, 0.0, 0.0]), parity="always")
    on_surface = sdf.signed_distance(np.array([1.0, 0.0, 0.0]), parity="always")

    assert outside.distance > 0.0
    assert abs(outside.distance - sphere_sdf([1.05, 0, 0], 1.0)) < TOL_M
    assert inside.distance < 0.0
    assert abs(inside.distance - sphere_sdf([0.95, 0, 0], 1.0)) < TOL_M
    assert abs(on_surface.distance) < TOL_M

    # Primary sign and ray-parity fallback must agree.
    assert outside.normal_sign == 1 and outside.parity_inside is False
    assert inside.normal_sign == -1 and inside.parity_inside is True


def test_sphere_parity_matches_analytic():
    sphere = make_sphere(radius=1.0, n_phi=128, n_theta=64)
    sdf = SignedDistanceField(sphere)
    assert sdf.ray_parity_inside(np.array([0.0, 0.0, 0.0])) is True
    assert sdf.ray_parity_inside(np.array([2.0, 0.0, 0.0])) is False


def test_box_sdf():
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    for p in ([1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.3, 0.3]):
        r = sdf.signed_distance(np.array(p, dtype=np.float64), parity="always")
        assert abs(r.distance - box_sdf(np.array(p, dtype=np.float64))) < TOL_M
        # Sign agreement between normal test and parity.
        expected_inside = box_sdf(np.array(p, dtype=np.float64)) < 0.0
        assert r.parity_inside == expected_inside


def test_box_vertex_and_edge_ties_never_collapse_to_zero():
    # Review regressions: the closest point is a box vertex/edge and the
    # offset is tangent to the returned face normal (dot == 0). The parity
    # fallback must decide the sign; zero is reserved for genuine contact.
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    cases = [
        [-1.0, -2.0, -2.0],  # vertex closest; expected +sqrt(2), was 0
        [1.5, 1.0, 0.5],  # tangential face tie; expected +0.5, was 0
        [1.0, 1.5, 0.5],
        [1.5, 0.5, 1.0],
        [0.5, 1.0, 1.5],
        [1.5, 1.0, 0.0],
        [1.5, 1.5, 1.5],
        [1.5, 1.0, 0.25],
    ]
    for p in cases:
        p = np.array(p, dtype=np.float64)
        r = sdf.signed_distance(p)  # default parity="auto"
        expected = box_sdf(p)
        assert expected > 0.0
        assert abs(r.distance - expected) < 1e-12, (p, r.distance, expected)
        assert not r.ambiguous
    r = sdf.signed_distance(np.array([-1.0, -2.0, -2.0]))
    assert abs(r.distance - np.sqrt(2.0)) < 1e-12


def test_box_all_corner_tangent_diagonals():
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                # Offset tangent to the x-face normal at the closest corner.
                p = np.array([sx, 2.0 * sy, 2.0 * sz])
                r = sdf.signed_distance(p)
                assert abs(r.distance - box_sdf(p)) < 1e-12
                assert r.distance > 0.0 and not r.ambiguous


def test_never_parity_inconclusive_is_flagged():
    # Documented limitation of parity="never": an inconclusive primary test
    # is flagged ambiguous (undecidable), never silently reported as contact.
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    p = np.array([-1.0, -2.0, -2.0])
    r = sdf.signed_distance(p, parity="never")
    if r.normal_sign == 0:
        assert r.ambiguous and r.distance == 0.0
    else:
        assert abs(r.distance - box_sdf(p)) < 1e-12


def test_batch_distances_match_pointwise_on_ties():
    # The batch API returns the same corrected values as the per-point API
    # (it does not surface the ambiguous flag; see its docstring).
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    pts = np.array(
        [[-1.0, -2.0, -2.0], [1.5, 1.0, 0.5], [0.0, 0.0, 0.0], [0.3, 0.3, 0.3]]
    )
    vals = sdf.signed_distances(pts)
    for v, p in zip(vals, pts):
        assert abs(v - box_sdf(p)) < 1e-12


def test_sphere_pole_topology_is_valid_and_measures_correctly():
    # Regression: coincident-vertex pole rings created degenerate triangles
    # and non-manifold edges, so validate_body(make_sphere()) failed.
    for n_phi, n_theta in ((48, 24), (128, 64)):
        validate_body(make_sphere(radius=1.0, n_phi=n_phi, n_theta=n_theta))
    sphere = make_sphere(radius=1.0, n_phi=128, n_theta=64)
    sdf = SignedDistanceField(sphere)
    # Above the north pole the pole vertex is exactly the closest point.
    assert abs(sdf.signed_distance(np.array([0.0, 1.05, 0.0])).distance - 0.05) < 1e-12
    # Below the pole the closest point can slide onto a fan edge by ~1e-5 m.
    assert abs(sdf.signed_distance(np.array([0.0, 0.95, 0.0])).distance + 0.05) < 1e-4
    assert sdf.signed_distance(np.array([0.0, 1.0, 0.0])).distance == 0.0
