"""Analytic closed-form body shapes with known signed distances.

These exist for two reasons:

1. To *verify* the mesh-based signed-distance gauge: every shape has a
   closed-form signed distance, so tests can assert the gauge's answer within
   a documented tolerance.
2. To serve as the body in the deterministic ``dress-and-inspect`` fixture
   when the caller wants a body with an exact analytic reference.

Shapes are meshed with deterministic lat-long / box topology and are
guaranteed closed and outward-oriented (orientation is fixed by construction,
then asserted by :func:`~button_studio.mesh.validate_body`).
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh, ensure_outward


def make_sphere(radius: float = 1.0, n_phi: int = 48, n_theta: int = 24) -> Mesh:
    """A lat-long sphere of ``radius`` metres, centered at the origin."""
    radius = float(radius)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)  # azimuth
    theta = np.linspace(0.0, np.pi, n_theta)  # polar: 0 = north pole

    vertices = []
    for t in theta:
        st = np.sin(t)
        ct = np.cos(t)
        for ph in phi:
            # y up, +z front: front (phi=0) along +z, around to +x at phi=pi/2.
            x = radius * st * np.sin(ph)
            y = radius * ct
            z = radius * st * np.cos(ph)
            vertices.append((x, y, z))
    vertices = np.asarray(vertices, dtype=np.float64)

    faces = []
    for it in range(n_theta - 1):
        for ip in range(n_phi):
            a = it * n_phi + ip
            b = it * n_phi + (ip + 1) % n_phi
            c = (it + 1) * n_phi + (ip + 1) % n_phi
            d = (it + 1) * n_phi + ip
            faces.append((a, b, d))
            faces.append((b, c, d))
    faces = np.asarray(faces, dtype=np.int64)

    m = Mesh(vertices=vertices, faces=faces, name="sphere")
    return ensure_outward(m)


def sphere_sdf(p: np.ndarray, radius: float = 1.0, center=(0.0, 0.0, 0.0)) -> float:
    """Closed-form signed distance to a sphere (positive outside)."""
    c = np.asarray(center, dtype=np.float64)
    return float(np.linalg.norm(p - c)) - float(radius)


def make_box(half_extents=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Mesh:
    """An axis-aligned box (12 triangles), closed and outward-oriented."""
    hx, hy, hz = (float(v) for v in half_extents)
    cx, cy, cz = (float(v) for v in center)
    vertices = np.asarray(
        [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            (0, 2, 1), (0, 3, 2),  # -z
            (4, 5, 6), (4, 6, 7),  # +z
            (0, 1, 5), (0, 5, 4),  # -y
            (2, 3, 7), (2, 7, 6),  # +y
            (0, 4, 7), (0, 7, 3),  # -x
            (1, 2, 6), (1, 6, 5),  # +x
        ],
        dtype=np.int64,
    )
    m = Mesh(vertices=vertices, faces=faces, name="box")
    return ensure_outward(m)


def box_sdf(p: np.ndarray, half_extents=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> float:
    """Closed-form signed distance to an axis-aligned box (positive outside)."""
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half_extents, dtype=np.float64)
    q = np.abs(p - c) - h
    outside = np.linalg.norm(np.maximum(q, 0.0))
    inside = float(np.minimum(np.max(q), 0.0))
    return outside + inside
