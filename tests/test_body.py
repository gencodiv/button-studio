import numpy as np

from button_studio.body import (
    PROFILE_MM,
    REGION_NAMES,
    make_mannequin,
    radius_profile_mm,
    region_index_for_y,
)
from button_studio.mesh import signed_volume, validate_body
from button_studio.sdf import SignedDistanceField
from button_studio.units import mm_to_m

_CTRL_Y = np.array([p[0] for p in PROFILE_MM], dtype=np.float64)
_CTRL_R = np.array([p[1] for p in PROFILE_MM], dtype=np.float64)


def _independent_radius_mm(y_mm):
    """Independent Catmull-Rom evaluation of the published control table.

    Every tangent is a slope dy/dx: central differences in the interior and
    one-sided differences divided by the control spacing at the ends. Written
    from the control table alone, not from the package's spline code.
    """
    y_mm = np.asarray(y_mm, dtype=np.float64)
    n = len(_CTRL_Y)
    m = np.empty(n)
    m[0] = (_CTRL_R[1] - _CTRL_R[0]) / (_CTRL_Y[1] - _CTRL_Y[0])
    m[-1] = (_CTRL_R[-1] - _CTRL_R[-2]) / (_CTRL_Y[-1] - _CTRL_Y[-2])
    m[1:-1] = (_CTRL_R[2:] - _CTRL_R[:-2]) / (_CTRL_Y[2:] - _CTRL_Y[:-2])
    out = np.empty_like(y_mm)
    for k, y in enumerate(y_mm):
        i = int(np.clip(np.searchsorted(_CTRL_Y, y) - 1, 0, n - 2))
        h = _CTRL_Y[i + 1] - _CTRL_Y[i]
        t = (y - _CTRL_Y[i]) / h
        t2, t3 = t * t, t * t * t
        out[k] = (
            (2 * t3 - 3 * t2 + 1) * _CTRL_R[i]
            + (t3 - 2 * t2 + t) * h * m[i]
            + (-2 * t3 + 3 * t2) * _CTRL_R[i + 1]
            + (t3 - t2) * h * m[i + 1]
        )
    return out


def test_mannequin_is_valid_closed_body():
    body = make_mannequin()
    facts = validate_body(body)
    assert facts["watertight"] is True
    assert facts["connected"] is True
    assert facts["outward_oriented"] is True
    assert facts["self_intersecting_triangle_pairs"] == 0
    assert signed_volume(body.vertices, body.faces) > 0.0


def test_mannequin_rings_match_independent_profile():
    """Every generated ring radius matches the independent physical profile."""
    body = make_mannequin()
    v = body.vertices
    heights_mm = np.linspace(0.0, 1500.0, 48)
    expected_m = mm_to_m(_independent_radius_mm(heights_mm))
    rad = np.hypot(v[:, 0], v[:, 2])
    for y_m, r_m in zip(mm_to_m(heights_mm), expected_m):
        ring = (v[:, 1] == y_m) & (rad > 0.0)  # exclude the cap centres
        assert int(ring.sum()) == 48
        assert np.allclose(rad[ring], r_m, rtol=0.0, atol=1e-12)


def test_hem_and_neck_profile_not_distorted():
    # Regression: unnormalised endpoint tangents bulged the hem (~288 mm at
    # 75 mm height) and collapsed the neck to the 5 mm clamp above ~1400 mm.
    heights = np.array([75.0, 1400.0, 1436.0, 1450.0])
    expected = _independent_radius_mm(heights)
    assert np.allclose(radius_profile_mm(heights), expected, rtol=0.0, atol=1e-9)
    assert 190.0 < expected[0] < 200.0  # hem stays near the base radius
    assert 70.0 < expected[3] < 90.0  # neck is a real taper, not the clamp


def test_neck_queries_match_independent_meridian_distance():
    # Independent true distance for a query in the phi=0 meridian plane of
    # the CAPPED surface of revolution: the minimum over (a) the side profile
    # hypot(z - r(y), y - y0), (b) the top cap disk, (c) the bottom cap disk.
    # The 2 mm allowance covers ring/chord discretisation of the 48x48 mesh.
    sdf = SignedDistanceField(make_mannequin())
    ys = np.arange(0.0, 1500.0 + 1e-9, 0.05)
    prof = _independent_radius_mm(ys)
    y_top, r_top = float(_CTRL_Y[-1]), float(_CTRL_R[-1])
    y_bot, r_bot = float(_CTRL_Y[0]), float(_CTRL_R[0])
    for y0_mm, z_mm, sign in ((1436.0, 0.0, -1), (1450.0, 300.0, +1)):
        side = float(np.hypot(z_mm - prof, ys - y0_mm).min())
        top = (
            abs(y_top - y0_mm)
            if abs(z_mm) <= r_top
            else float(np.hypot(abs(z_mm) - r_top, y_top - y0_mm))
        )
        bottom = (
            abs(y0_mm - y_bot)
            if abs(z_mm) <= r_bot
            else float(np.hypot(abs(z_mm) - r_bot, y0_mm - y_bot))
        )
        d_m = min(side, top, bottom) / 1000.0
        r = sdf.signed_distance(np.array([0.0, y0_mm / 1000.0, z_mm / 1000.0]))
        assert not r.ambiguous
        assert r.distance * sign > 0.0
        assert abs(abs(r.distance) - d_m) < 2e-3


def test_mannequin_regions():
    body = make_mannequin()
    assert list(body.region_names) == REGION_NAMES
    # Region index is monotone with height.
    ys = body.vertices[:, 1]
    idx = body.region
    order = np.argsort(ys)
    assert np.all(np.diff(idx[order]) >= 0)


def test_mannequin_deterministic_build():
    a = make_mannequin()
    b = make_mannequin()
    assert a.sha256() == b.sha256()
    assert np.array_equal(a.vertices, b.vertices)
    assert np.array_equal(a.faces, b.faces)


def test_region_index_for_y():
    idx = region_index_for_y(np.array([0.0, 0.2, 0.5, 1.0, 1.4]))
    # 0.0→hem(0), 0.2→hem(0), 0.5→hip(1), 1.0→waist(2), 1.4→neck(4)
    assert list(idx) == [0, 0, 1, 2, 4]
