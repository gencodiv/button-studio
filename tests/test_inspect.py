import numpy as np

from button_studio.analytic import make_sphere, sphere_sdf
from button_studio.body import make_mannequin
from button_studio.garment import GarmentSpec, build_garment
from button_studio.inspect import InspectConfig, inspect
from button_studio.mesh import Mesh


def test_ease_is_positive_and_approx_ease():
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=12.0))
    res = inspect(body, garment)
    assert res.passed is True
    p = res.percentiles_mm()
    assert p["min"] > 0.0
    # Reference clearance ≈ ease, within the mesh discretisation tolerance.
    assert 11.0 <= p["min"] <= 12.1
    assert 11.0 <= p["p50"] <= 12.1
    assert res.classification_counts()["penetrating"] == 0
    assert len(res.body_garment_intersections) == 0


def test_contact_is_zero_clearance():
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=0.0))
    res = inspect(body, garment)
    # Measurement: exactly coincident → clearance 0, classified contact.
    assert res.percentiles_mm()["min"] == 0.0
    counts = res.classification_counts()
    assert counts["contact"] == int(res.sample_sdf_m.size)
    assert counts["ease"] == 0 and counts["penetrating"] == 0
    # By design, coincident surfaces fail the exact intersection gate.
    assert "body_cloth_intersecting_pairs" in res.failing_gates


def test_small_positive_ease_has_no_spurious_self_collisions():
    # Regression: at +1 mm ease the garment's near-tangent vertex-sharing
    # neighbours produced 7 spurious self-collisions under the fixed
    # distance tolerance; the rounding-aware predicate keeps contact contact.
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=1.0))
    res = inspect(body, garment)
    assert res.garment_self_intersections == []
    assert res.passed is True


def test_penetration_is_negative_clearance():
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=-5.0))
    res = inspect(body, garment)
    assert res.passed is False
    assert "min_clearance" in res.failing_gates
    p = res.percentiles_mm()
    assert p["min"] < 0.0
    assert abs(p["min"] - (-5.0)) < 0.1
    counts = res.classification_counts()
    assert counts["penetrating"] == int(res.sample_sdf_m.size)


def _crossing_triangle():
    # A triangle in the z=0 plane whose three vertices are all OUTSIDE the
    # unit sphere but whose interior crosses the sphere surface.
    return np.array(
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64
    )


def test_crossing_away_from_vertices_distinguishes_sampling_from_guarantee():
    body = make_sphere(radius=1.0, n_phi=64, n_theta=32)
    garment = Mesh(
        vertices=_crossing_triangle(),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        name="crossing-tri",
    )

    # Vertex-only sampling: all three vertices are outside → clearance says
    # "no penetration", but the EXACT collision gate still catches the crossing.
    vert_only = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert vert_only.percentiles_mm()["min"] > 0.0
    assert len(vert_only.body_garment_intersections) > 0
    assert vert_only.passed is False

    # With a face-interior (centroid) sample, the sampled clearance also
    # reports the penetration, and the centroid analytic SDF confirms it.
    with_centroid = inspect(
        body, garment, InspectConfig(face_sample_scheme="centroid")
    )
    assert with_centroid.percentiles_mm()["min"] < 0.0
    assert with_centroid.classification_counts()["penetrating"] >= 1
    # Both mechanisms agree the garment fails.
    assert with_centroid.passed is False


def test_crossing_vertices_are_outside_and_centroid_inside():
    body = make_sphere(radius=1.0, n_phi=64, n_theta=32)
    tri = _crossing_triangle()
    from button_studio.sdf import SignedDistanceField

    sdf = SignedDistanceField(body)
    for v in tri:
        assert sdf.signed_distance(v).distance > 0.0
    centroid = tri.mean(axis=0)
    d = sdf.signed_distance(centroid).distance
    assert d < 0.0
    # Analytic cross-check within the sphere-mesh tolerance.
    assert abs(d - sphere_sdf(centroid, 1.0)) < 5e-3


def test_region_report_masks_by_height_band():
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec())
    res = inspect(body, garment)
    rep = res.region_report()
    # The dress band covers hip, waist and bust (not hem or neck).
    for name in ("hip", "waist", "bust"):
        assert name in rep
        assert rep[name]["n"] > 0
    assert "hem" not in rep
    assert "neck" not in rep
