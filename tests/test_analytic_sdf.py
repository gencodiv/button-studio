import numpy as np

from button_studio.analytic import box_sdf, make_box, make_sphere, sphere_sdf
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
