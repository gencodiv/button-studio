import numpy as np
import pytest

from button_studio.analytic import make_box
from button_studio.mesh import (
    Mesh,
    ValidationError,
    ensure_outward,
    validate_body,
    validate_garment,
)


def _box_mesh():
    box = make_box((1.0, 1.0, 1.0))
    return box.vertices, box.faces


def test_open_body_rejected():
    v, f = _box_mesh()
    # Remove one face → the box is no longer closed.
    mesh = Mesh(vertices=v, faces=f[1:], name="open-box")
    with pytest.raises(ValidationError):
        validate_body(mesh)


def test_nan_vertex_rejected():
    v, f = _box_mesh()
    v = v.copy()
    v[0, 0] = np.nan
    mesh = Mesh(vertices=v, faces=f, name="nan-box")
    with pytest.raises(ValidationError) as exc:
        validate_body(mesh)
    assert "non-finite" in str(exc.value)


def test_degenerate_triangle_rejected():
    v, f = _box_mesh()
    f = f.copy()
    # Collapse a triangle to a segment by duplicating a vertex index.
    f[0] = (f[0, 0], f[0, 0], f[0, 1])
    mesh = Mesh(vertices=v, faces=f, name="degenerate-box")
    with pytest.raises(ValidationError) as exc:
        validate_body(mesh)
    assert "degenerate" in str(exc.value)


def test_nonmanifold_edge_rejected():
    # Three triangles sharing one edge (0,1).
    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    mesh = Mesh(vertices=v, faces=f, name="nonmanifold")
    with pytest.raises(ValidationError) as exc:
        validate_body(mesh)
    assert "non-manifold" in str(exc.value)


def test_inverted_orientation_rejected():
    v, f = _box_mesh()
    # Reverse every face → signed volume is negative.
    mesh = Mesh(vertices=v, faces=f[:, ::-1], name="inverted-box")
    with pytest.raises(ValidationError) as exc:
        validate_body(mesh)
    assert "outward" in str(exc.value)


def test_inward_separate_component_rejected():
    # Review case: outward unit box + separate inward half-size box at
    # (4,0,0). The aggregate signed volume is positive (8 - 1 = 7), so an
    # aggregate-only orientation check would pass it; the connected-body
    # contract refuses it.
    outer = make_box((1.0, 1.0, 1.0))
    inner = make_box((0.5, 0.5, 0.5), center=(4.0, 0.0, 0.0))
    mixed = Mesh(
        vertices=np.vstack([outer.vertices, inner.vertices]),
        faces=np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)]),
        name="mixed-orientation",
    )
    with pytest.raises(ValidationError) as exc:
        validate_body(mixed)
    assert "connected" in str(exc.value)


def test_nested_outward_shells_rejected():
    # Both shells outward: the inner one is not a cavity (a cavity would need
    # inward orientation), and nested shells break ray parity.
    box = make_box((1.0, 1.0, 1.0))
    nested = Mesh(
        vertices=np.vstack([box.vertices * 2.0, box.vertices * 0.5]),
        faces=np.vstack([box.faces, box.faces + len(box.vertices)]),
        name="nested",
    )
    with pytest.raises(ValidationError) as exc:
        validate_body(nested)
    assert "connected" in str(exc.value)


def test_overlapping_shells_rejected():
    box = make_box((1.0, 1.0, 1.0))
    shifted = make_box((1.0, 1.0, 1.0), center=(1.0, 0.0, 0.0))
    overlapping = Mesh(
        vertices=np.vstack([box.vertices, shifted.vertices]),
        faces=np.vstack([box.faces, shifted.faces + len(box.vertices)]),
        name="overlapping",
    )
    with pytest.raises(ValidationError) as exc:
        validate_body(overlapping)
    assert "connected" in str(exc.value)


def _torus(major, minor, nu=48, nv=24):
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    verts = []
    for a in u:
        for b in v:
            rad = major + minor * np.cos(b)
            verts.append((rad * np.cos(a), minor * np.sin(b), rad * np.sin(a)))
    faces = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            faces.append((a, b, d))
            faces.append((b, c, d))
    return ensure_outward(
        Mesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), name="torus")
    )


def test_self_intersecting_body_rejected():
    # Spindle torus (minor > major): closed and consistently oriented, but
    # the surface crosses itself near the axis.
    with pytest.raises(ValidationError) as exc:
        validate_body(_torus(major=0.5, minor=1.0))
    assert "self-intersecting" in str(exc.value)


def test_embedded_torus_accepted():
    # Positive control: a ring torus is a valid connected closed body.
    validate_body(_torus(major=2.0, minor=0.5))


def test_scale_invariant_validation_and_below_guard_degeneracy():
    box = make_box((1.0, 1.0, 1.0))
    # Uniform scale is a valid body: validation is scale-invariant (metres,
    # no rescaling). 1e-12 m half-extents stay far above the ray-parity guard.
    tiny = Mesh(box.vertices * 1e-12, box.faces, name="tiny")
    validate_body(tiny)
    # At or below the guard (area-normal <= 1e-30 m^2) the parity fallback
    # cannot see the triangles: refused as degenerate, fail-closed.
    micro = Mesh(box.vertices * 1e-16, box.faces, name="micro")
    with pytest.raises(ValidationError) as exc:
        validate_body(micro)
    assert "degenerate" in str(exc.value)


def test_garment_allows_open_but_rejects_nonmanifold():
    v, f = _box_mesh()
    # Open garment (a single face) is allowed.
    open_g = Mesh(vertices=v, faces=f[:1], name="open-garment")
    validate_garment(open_g)  # must not raise

    # Non-manifold (>2 faces per edge) is rejected.
    nonmanifold = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int64)
    bad = Mesh(vertices=v, faces=nonmanifold, name="bad-garment")
    with pytest.raises(ValidationError):
        validate_garment(bad)
