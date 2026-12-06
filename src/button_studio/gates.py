"""Acceptance gates (frozen, versioned).

The gauge's acceptance is a set of named, numeric gates. They split into two
categories that the report keeps strictly separate:

* **Collision guarantees** — exact, independent of sampling:
  ``body_garment_intersecting_triangles`` and
  ``garment_self_intersecting_triangles`` use reliable float64 same-side
  culling followed by exact rational triangle-triangle predicates. Adjacent
  pairs retain their documented relative transversality guards.
  They answer "does the garment cross the body surface / itself", for *any*
  point of the surface, not just sample points.

* **Sampled measurements** — ``min_clearance_mm`` is the minimum signed
  distance over a *declared* sample set (garment vertices plus per-face
  barycentric samples). It is a measurement, not a guarantee: a penetration
  between sample points is caught by the collision gate (if it crosses the
  surface) but is not visible to the clearance measurement unless a sample
  lands there.

A gate set is immutable and versioned; numbers may never be loosened — a
change is a new version plus an independent review (see ADR.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class GateSet:
    version: str = "button-studio-gates/v1"
    #: Max garment self-intersecting triangle pairs (excluding shared vertices).
    cloth_cloth_intersecting_pairs: int = 0
    #: Max body-garment intersecting triangle pairs.
    body_cloth_intersecting_pairs: int = 0
    #: Minimum clearance over samples, in metres (>= 0 means no penetration).
    min_clearance_m: float = 0.0
    #: Max non-finite coordinates.
    non_finite_coordinates: int = 0
    #: Max garment vertices outside the body AABB grown by this margin (m).
    box_growth_m: float = 0.5


DEFAULT_GATES = GateSet()


def _counts_pass(value: int, limit: int) -> bool:
    return value <= limit


def evaluate(
    gates: GateSet,
    *,
    body_garment_intersecting: int,
    garment_self_intersecting: int,
    min_clearance_m: float,
    non_finite: int,
    vertices_outside_box: int,
) -> Tuple[bool, List[str]]:
    """Return ``(passed, failing_gates)``."""
    failing: List[str] = []
    if not _counts_pass(body_garment_intersecting, gates.body_cloth_intersecting_pairs):
        failing.append("body_cloth_intersecting_pairs")
    if not _counts_pass(garment_self_intersecting, gates.cloth_cloth_intersecting_pairs):
        failing.append("cloth_cloth_intersecting_pairs")
    if min_clearance_m < gates.min_clearance_m:
        failing.append("min_clearance")
    if not _counts_pass(non_finite, gates.non_finite_coordinates):
        failing.append("non_finite_coordinates")
    if vertices_outside_box > 0:
        failing.append("vertices_outside_body_box")
    return (len(failing) == 0, failing)
