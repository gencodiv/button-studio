"""Synthetic garment construction and deterministic geometric dress.

The garment is an **open** triangular mesh built from a height band of the
body: each body face whose vertices all lie in ``[y_min, y_max]`` is kept, and
each garment vertex is placed at ``body_vertex + ease * outward_normal``. This
is the *deterministic geometric dress* — a stylised reference placement, not a
cloth-physics simulation. It produces a reference fit whose clearance equals
the requested ease to first order, with a documented discretisation tolerance
on curved regions.

Because the garment inherits the body's topology over the band, its vertices
carry the body region of their source vertex, which is what makes the
region-masked clearance report possible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .mesh import Mesh, ValidationError, vertex_normals
from .units import mm_to_m


@dataclass(frozen=True)
class GarmentSpec:
    """Parameters of the deterministic geometric dress."""

    y_min_mm: float = 500.0
    y_max_mm: float = 1250.0
    ease_mm: float = 12.0  # positive = ease, 0 = contact, negative = penetration

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.ease_mm, self.y_min_mm, self.y_max_mm)):
            raise ValidationError("ease and band limits must be finite")
        if self.y_min_mm >= self.y_max_mm:
            raise ValidationError("the lower band limit must be below the upper limit")

    @property
    def y_min_m(self) -> float:
        return mm_to_m(self.y_min_mm)

    @property
    def y_max_m(self) -> float:
        return mm_to_m(self.y_max_mm)

    @property
    def ease_m(self) -> float:
        return mm_to_m(self.ease_mm)


def build_garment(body: Mesh, spec: GarmentSpec, name: str = "garment") -> Mesh:
    """Offset a height band of ``body`` outward by ``spec.ease_mm``.

    Returns an open triangular mesh (cut at the top and bottom of the band).
    """
    y_min = spec.y_min_m
    y_max = spec.y_max_m
    ease = spec.ease_m

    V = body.vertices
    F = body.faces
    norms = vertex_normals(V, F)

    # Faces fully inside the band (all three vertices within [y_min, y_max]).
    band_mask = np.all((V[F, 1] >= y_min) & (V[F, 1] <= y_max), axis=1)
    selected_faces = F[band_mask]

    if not len(selected_faces):
        raise ValidationError("the height band contains no body faces")
    used = np.unique(selected_faces)
    remap = {int(old): i for i, old in enumerate(used)}
    new_faces = np.asarray(
        [[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in selected_faces],
        dtype=np.int64,
    )

    sub_vertices = V[used] + ease * norms[used]
    region = body.region[used] if body.region is not None else None

    return Mesh(
        vertices=np.ascontiguousarray(sub_vertices, dtype=np.float64),
        faces=np.ascontiguousarray(new_faces, dtype=np.int64),
        region=region,
        region_names=list(body.region_names) if body.region_names else None,
        name=name,
    )
