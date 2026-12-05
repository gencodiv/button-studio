import numpy as np

from button_studio.analytic import box_sdf, make_box, make_sphere, sphere_sdf
from button_studio.mesh import validate_body
from button_studio.sdf import SignedDistanceField

#: Mesh-vs-analytic tolerance for a lat-long sphere at n_phi=128 / n_theta=64.
TOL_M = 5e-3  # 5 mm


def test_sphere_sdf_positive_contact_penetration():
    sphere = make_sphere(radius=1.0, n_phi=128, n_theta=64)
    sdf = SignedDistanceField(sphere)

    outside = sdf.signed_distance(np.array([1.05, 0.0, 0.0]), fallback="always")
    inside = sdf.signed_distance(np.array([0.95, 0.0, 0.0]), fallback="always")
    on_surface = sdf.signed_distance(np.array([1.0, 0.0, 0.0]), fallback="always")

    assert outside.distance > 0.0
    assert abs(outside.distance - sphere_sdf([1.05, 0, 0], 1.0)) < TOL_M
    assert inside.distance < 0.0
    assert abs(inside.distance - sphere_sdf([0.95, 0, 0], 1.0)) < TOL_M
    assert abs(on_surface.distance) < TOL_M

    # Primary sign and winding membership fallback must agree.
    assert outside.normal_sign == 1 and outside.fallback_inside is False
    assert inside.normal_sign == -1 and inside.fallback_inside is True


def test_sphere_winding_matches_analytic():
    sphere = make_sphere(radius=1.0, n_phi=128, n_theta=64)
    sdf = SignedDistanceField(sphere)
    assert sdf.winding_inside(np.array([0.0, 0.0, 0.0])) is True
    assert sdf.winding_inside(np.array([2.0, 0.0, 0.0])) is False


def test_box_sdf():
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    for p in ([1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.3, 0.3]):
        r = sdf.signed_distance(np.array(p, dtype=np.float64), fallback="always")
        assert abs(r.distance - box_sdf(np.array(p, dtype=np.float64))) < TOL_M
        # Sign agreement between normal test and membership.
        expected_inside = box_sdf(np.array(p, dtype=np.float64)) < 0.0
        assert r.fallback_inside == expected_inside


def test_box_vertex_and_edge_ties_never_collapse_to_zero():
    # Review regressions: the closest point is a box vertex/edge and the
    # offset is tangent to the returned face normal (dot == 0). The membership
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
        r = sdf.signed_distance(p)  # default fallback="auto"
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


def test_never_fallback_inconclusive_is_flagged():
    # Documented limitation of fallback="never": an inconclusive primary test
    # is flagged ambiguous (undecidable), never silently reported as contact.
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    p = np.array([-1.0, -2.0, -2.0])
    r = sdf.signed_distance(p, fallback="never")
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


def test_box_shared_edge_membership_cases():
    # Review cases where ray-crossing parity double-counted or missed hits on
    # shared edges/diagonals and flipped the sign of exterior points.
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    for p in ([-1.0, -1.5, -0.5], [-1.0, -0.5, -2.0], [-1.0, -2.5, -2.5]):
        p = np.array(p, dtype=np.float64)
        r = sdf.signed_distance(p)
        assert abs(r.distance - box_sdf(p)) < 1e-12
        assert r.distance > 0.0 and not r.ambiguous
    p = np.array([-0.5, -0.5, 0.0])
    assert sdf.winding_inside(p) is True
    r = sdf.signed_distance(p)
    assert abs(r.distance - box_sdf(p)) < 1e-12 and r.distance < 0.0


def test_box_lattice_single_and_batch_authoritative():
    # A fixed lattice covering exterior, face/edge/corner contact, and
    # interior points; single-point and batch APIs must agree with the
    # closed-form box distance everywhere.
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    coords = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    pts = np.array([[x, y, z] for x in coords for y in coords for z in coords])
    expected = np.array([box_sdf(p) for p in pts])
    single = np.array([sdf.signed_distance(p).distance for p in pts])
    batch = sdf.signed_distances(pts)
    assert np.allclose(single, expected, rtol=0.0, atol=1e-12)
    assert np.array_equal(batch, single)


def test_box_contact_and_grazing_cases():
    box = make_box((1.0, 1.0, 1.0))
    sdf = SignedDistanceField(box)
    for p in ([1, 0.5, 0.5], [1, 1, 0.5], [1, 1, 1], [0, 0, 1], [-1, -1, -1]):
        assert sdf.signed_distance(np.array(p, dtype=np.float64)).distance == 0.0
    for p, want in (
        ([1.5, 1.0, 0.5], 0.5),
        ([2.0, 1.0, 1.0], 1.0),
        ([1.5, 1.5, 1.5], float(np.sqrt(0.75))),
    ):
        r = sdf.signed_distance(np.array(p, dtype=np.float64))
        assert abs(r.distance - want) < 1e-12
        assert not r.ambiguous


def _ref_point_tri_distance(p, a, b, c):
    """Independent point-to-triangle distance: plane projection with a
    barycentric inside test, else the minimum over the three edge segments.
    Different formulation from the gauge's region-classification method."""
    n = np.cross(b - a, c - a)
    proj = p - n * (float(np.dot(p - a, n)) / float(np.dot(n, n)))
    v0, v1, v2 = b - a, c - a, proj - a
    d00, d01, d11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
    d20, d21 = float(v2 @ v0), float(v2 @ v1)
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
        return float(np.linalg.norm(p - proj))

    def seg(s, t):
        d = t - s
        tt = float(np.clip(np.dot(p - s, d) / np.dot(d, d), 0.0, 1.0))
        return float(np.linalg.norm(p - (s + tt * d)))

    return min(seg(a, b), seg(b, c), seg(c, a))


def _convex_margin(mesh, p):
    """Max signed distance to the face planes of an outward-oriented convex
    body: <= 0 inside, > 0 outside. Independent membership oracle."""
    margin = -np.inf
    for f in mesh.faces:
        a, b, c = mesh.vertices[f]
        n = np.cross(b - a, c - a)
        margin = max(margin, float(np.dot(p - a, n)) / float(np.linalg.norm(n)))
    return margin


def test_coarse_sphere_sharp_vertex_membership_authoritative():
    # Review case: at a sharp vertex several faces tie as closest; the
    # returned face normal can contradict true membership. Membership must
    # win, in both the single-point and batch APIs.
    sp = make_sphere(1.0, 3, 3)
    validate_body(sp)
    sdf = SignedDistanceField(sp)
    p = np.array([-0.5067, 1.0783, 0.7074])
    assert _convex_margin(sp, p) > 0.0  # outside the circumscribed sphere
    r = sdf.signed_distance(p)
    dref = min(_ref_point_tri_distance(p, *sp.vertices[f]) for f in sp.faces)
    assert r.distance > 0.0
    assert abs(r.distance - dref) < 1e-12
    assert sdf.signed_distances(p[None])[0] == r.distance


def test_coarse_sphere_lattice_signs_and_distances():
    sp = make_sphere(1.0, 3, 3)
    sdf = SignedDistanceField(sp)
    dirs = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
            [1, -1, 0.5],
            [-0.5067, 1.0783, 0.7074],
        ],
        dtype=np.float64,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for radius in (0.1, 0.3, 0.5, 0.8, 1.2, 2.0):
        for d in dirs:
            p = radius * d
            r = sdf.signed_distance(p)
            dref = min(
                _ref_point_tri_distance(p, *sp.vertices[f]) for f in sp.faces
            )
            assert abs(abs(r.distance) - dref) < 1e-12
            margin = _convex_margin(sp, p)
            if abs(margin) > 1e-9:  # skip razor-edge membership ties
                assert (r.distance < 0.0) == (margin <= 0.0)
            assert sdf.signed_distances(p[None])[0] == r.distance
