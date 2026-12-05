"""Deterministic synthetic mannequin (dress form) geometry.

The mannequin is a *surface of revolution* around the vertical ``y`` axis:
a smooth radius profile ``r(y)`` swept around ``y``, capped at the neck
(top) and the base (bottom). It is therefore a closed genus-0 2-manifold by
construction, which is exactly the contract the signed-distance gauge needs.

The profile is a Catmull-Rom spline through a fixed table of
``(height_mm, radius_mm)`` control points. Regions are height bands, so the
region report is a property of construction rather than a post-hoc guess.

All vertex coordinates are stored in **metres** (``y up, +z front``); the
control table is expressed in millimetres and converted exactly once here.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .mesh import Mesh, ensure_outward
from .units import mm_to_m

#: Control table for the dress-form radius profile: (height_mm, radius_mm).
#: Radii are chosen in the range of an EN 13402-3 size-S torso (bust ~86 cm,
#: waist ~70 cm, hip ~94 cm) so that readback girths are physically sensible,
#: but they are stylised — the mannequin is a *synthetic* reference, not a
#: body scan.
PROFILE_MM = [
    (0.0, 190.0),     # base / hem
    (150.0, 195.0),   # lower hip
    (450.0, 150.0),   # hip
    (800.0, 112.0),   # waist
    (1100.0, 137.0),  # bust
    (1350.0, 120.0),  # shoulder
    (1500.0, 55.0),   # neck
]

#: Height (in metres) of the mannequin.
MANNEQUIN_HEIGHT_M = mm_to_m(1500.0)

#: Region names, in ascending height order.
REGION_NAMES = ["hem", "hip", "waist", "bust", "neck"]

#: Region boundaries by lower height bound (metres). A vertex belongs to the
#: highest band whose lower bound is at or below its ``y`` coordinate.
_REGION_LOWER_M = [mm_to_m(y) for y in (0.0, 450.0, 800.0, 1100.0, 1350.0)]


def _catmull_rom(
    xs: np.ndarray, ys: np.ndarray, xq: np.ndarray
) -> np.ndarray:
    """Evaluate a Catmull-Rom spline through ``(xs, ys)`` at ``xq``.

    Deterministic piecewise-cubic interpolation with clamped endpoints.
    """
    n = len(xs)
    if n < 2:
        return np.full_like(xq, ys[0] if n else 0.0)

    # Tangent at each control point: central differences in the interior,
    # one-sided slopes at the ends. Every tangent is a derivative dy/dx, so
    # the endpoint differences are divided by the control spacing too — the
    # control heights are unevenly spaced, and an unnormalised endpoint
    # difference would distort the first and last segments (hem and neck).
    m = np.zeros(n)
    m[0] = (ys[1] - ys[0]) / (xs[1] - xs[0])
    m[-1] = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    if n > 2:
        m[1:-1] = (ys[2:] - ys[:-2]) / (xs[2:] - xs[:-2])

    out = np.empty_like(xq)
    for k, x in enumerate(xq):
        if x <= xs[0]:
            out[k] = ys[0] + m[0] * (x - xs[0])
            continue
        if x >= xs[-1]:
            out[k] = ys[-1] + m[-1] * (x - xs[-1])
            continue
        i = int(np.searchsorted(xs, x) - 1)
        i = max(0, min(i, n - 2))
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        m0, m1 = m[i], m[i + 1]
        t = (x - x0) / (x1 - x0)
        t2 = t * t
        t3 = t2 * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        out[k] = h00 * y0 + h10 * (x1 - x0) * m0 + h01 * y1 + h11 * (x1 - x0) * m1
    return out


def radius_profile_mm(heights_mm: np.ndarray) -> np.ndarray:
    """Radius (mm) of the dress form at each ``heights_mm`` value."""
    ctrl_y = np.asarray([p[0] for p in PROFILE_MM], dtype=np.float64)
    ctrl_r = np.asarray([p[1] for p in PROFILE_MM], dtype=np.float64)
    r = _catmull_rom(ctrl_y, ctrl_r, np.asarray(heights_mm, dtype=np.float64))
    return np.maximum(r, 5.0)


def region_index_for_y(y_m: np.ndarray) -> np.ndarray:
    """Region index (into :data:`REGION_NAMES`) for each height in metres."""
    idx = np.zeros(y_m.shape, dtype=np.int64)
    for i, lo in enumerate(_REGION_LOWER_M):
        idx[y_m >= lo] = i
    return idx


def make_mannequin(n_y: int = 48, n_phi: int = 48) -> Mesh:
    """Build the deterministic dress-form mannequin mesh (metres).

    Parameters
    ----------
    n_y:
        Number of rings along the height (including the two caps' centres are
        added separately).
    n_phi:
        Number of samples around the revolution.
    """
    heights_mm = np.linspace(0.0, 1500.0, n_y)
    radii_mm = radius_profile_mm(heights_mm)
    radii_m = mm_to_m(radii_mm)
    heights_m = mm_to_m(heights_mm)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    vertices: List[Tuple[float, float, float]] = []
    for yi in range(n_y):
        r = radii_m[yi]
        y = heights_m[yi]
        for pj in phi:
            x = r * np.sin(pj)
            z = r * np.cos(pj)
            vertices.append((float(x), float(y), float(z)))

    # Cap centres.
    bottom_center = len(vertices)
    vertices.append((0.0, float(heights_m[0]), 0.0))
    top_center = len(vertices)
    vertices.append((0.0, float(heights_m[-1]), 0.0))

    V = np.asarray(vertices, dtype=np.float64)

    faces: List[Tuple[int, int, int]] = []

    # Side quads (outward, consistently wound).
    for yi in range(n_y - 1):
        for pj in range(n_phi):
            a = yi * n_phi + pj
            b = yi * n_phi + (pj + 1) % n_phi
            c = (yi + 1) * n_phi + (pj + 1) % n_phi
            d = (yi + 1) * n_phi + pj
            faces.append((a, b, d))
            faces.append((b, c, d))

    # Bottom cap (fan: centre, next, current) → outward -y.
    for pj in range(n_phi):
        r_cur = pj
        r_next = (pj + 1) % n_phi
        faces.append((bottom_center, r_next, r_cur))

    # Top cap (fan: centre, current, next) → outward +y.
    for pj in range(n_phi):
        r_cur = (n_y - 1) * n_phi + pj
        r_next = (n_y - 1) * n_phi + (pj + 1) % n_phi
        faces.append((top_center, r_cur, r_next))

    F = np.asarray(faces, dtype=np.int64)

    # Region per vertex by height band.
    region = region_index_for_y(V[:, 1])

    mesh = Mesh(
        vertices=V,
        faces=F,
        region=region,
        region_names=list(REGION_NAMES),
        name="mannequin",
    )
    return ensure_outward(mesh)
