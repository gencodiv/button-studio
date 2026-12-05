import numpy as np
import pytest

from button_studio.analytic import make_box
from button_studio.mesh import Mesh, ValidationError, validate_body, validate_garment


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
