"""Dress-and-inspect measurement: clearance, regions, and gates.

``inspect`` is the independent checker. It recomputes every number from
vertex positions and topology only, and never trusts the producer. It returns
an :class:`InspectionResult` that separates collision *guarantees* (exact
triangle-triangle intersection) from *sampled* clearance measurements, and
reports failing samples so a failure is debuggable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .gates import DEFAULT_GATES, GateSet, evaluate
from .geometry import (
    BVH,
    adjacent_tri_tri_improper,
    candidate_triangle_pairs,
    self_candidate_pairs,
    tri_tri_intersect,
)
from .mesh import Mesh
from .sdf import SignedDistanceField
from .units import GEOMETRIC_TOLERANCE_M, m_to_mm


@dataclass
class InspectConfig:
    #: Per-face sample scheme: "centroid" (one sample per face at the centroid).
    face_sample_scheme: str = "centroid"
    #: Contact classification tolerance in metres (|sdf| <= tol is contact).
    contact_tol_m: float = GEOMETRIC_TOLERANCE_M
    #: Body AABB growth margin for the out-of-box gate, in metres.
    box_growth_m: float = 0.5


@dataclass
class InspectionResult:
    body: Mesh
    garment: Mesh
    config: InspectConfig

    sample_points: np.ndarray = field(repr=False)  # (S, 3)
    sample_kinds: np.ndarray = field(repr=False)  # (S,) 0=vertex, 1=face-centroid
    sample_regions: np.ndarray = field(repr=False)  # (S,) region index
    sample_sdf_m: np.ndarray = field(repr=False)  # (S,) signed distance (m)

    body_garment_intersections: List[Tuple[int, int]] = field(default_factory=list)
    garment_self_intersections: List[Tuple[int, int]] = field(default_factory=list)
    vertices_outside_box: int = 0
    non_finite: int = 0

    gates: GateSet = field(default_factory=lambda: DEFAULT_GATES)
    passed: bool = False
    failing_gates: List[str] = field(default_factory=list)
    sign_disagreement_samples: List[int] = field(default_factory=list)

    @property
    def clearance_mm(self) -> np.ndarray:
        return m_to_mm(self.sample_sdf_m)

    @property
    def region_names(self) -> Optional[List[str]]:
        return self.body.region_names

    def percentiles_mm(self, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
        vals = self.clearance_mm if mask is None else self.clearance_mm[mask]
        if vals.size == 0:
            return {"min": 0.0, "p5": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "n": 0}
        return {
            "min": float(vals.min()),
            "p5": float(np.percentile(vals, 5)),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(vals.max()),
            "n": int(vals.size),
        }

    def region_report(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        if self.region_names is None:
            return out
        for idx, name in enumerate(self.region_names):
            mask = self.sample_regions == idx
            if int(mask.sum()) == 0:
                continue
            out[name] = self.percentiles_mm(mask)
        return out

    def classification_counts(self) -> Dict[str, int]:
        # Values have already been snapped to zero within the contact tolerance.
        penetrating = int(np.sum(self.sample_sdf_m < 0.0))
        contact = int(np.sum(self.sample_sdf_m == 0.0))
        ease = int(np.sum(self.sample_sdf_m > 0.0))
        return {"ease": ease, "contact": contact, "penetrating": penetrating}


def _sample_garment(
    garment: Mesh, scheme: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(points, kinds, regions)`` for the garment sample set."""
    points = [garment.vertices]
    kinds = [np.zeros(garment.n_vertices, dtype=np.int64)]
    regs = [garment.region if garment.region is not None else np.zeros(garment.n_vertices, dtype=np.int64)]

    if scheme == "centroid":
        tris = garment.vertices[garment.faces]
        centroids = tris.mean(axis=1)
        points.append(centroids)
        kinds.append(np.ones(garment.n_faces, dtype=np.int64))
        if garment.region is not None:
            creg = garment.region[garment.faces[:, 0]]
        else:
            creg = np.zeros(garment.n_faces, dtype=np.int64)
        regs.append(creg)
    elif scheme not in ("none",):
        raise ValueError(f"unknown face_sample_scheme: {scheme}")

    return (
        np.concatenate(points, axis=0),
        np.concatenate(kinds, axis=0),
        np.concatenate(regs, axis=0),
    )


def inspect(
    body: Mesh, garment: Mesh, config: Optional[InspectConfig] = None
) -> InspectionResult:
    """Run the independent checker and return an :class:`InspectionResult`."""
    config = config or InspectConfig()

    sdf = SignedDistanceField(body)

    points, kinds, regions = _sample_garment(garment, config.face_sample_scheme)
    sdf_vals = np.empty(points.shape[0], dtype=np.float64)
    disagreements: List[int] = []
    for i in range(points.shape[0]):
        r = sdf.signed_distance(points[i], fallback="auto")
        sdf_vals[i] = r.distance
        if r.ambiguous:
            disagreements.append(i)

    # Snap values within the contact tolerance to exactly zero, so that a
    # coincident (contact) surface is reported as 0, not as a floating-point
    # epsilon of penetration. Penetration is therefore ``sdf < 0`` strictly.
    tol = config.contact_tol_m
    sdf_vals[np.abs(sdf_vals) <= tol] = 0.0

    # Exact collision gates (guarantees, not sampling).
    body_bvh = BVH(body.vertices, body.faces)
    garment_bvh = BVH(garment.vertices, garment.faces)
    body_garment_intersections = _intersecting_pairs(body, garment, body_bvh, garment_bvh)
    garment_self_intersections = _self_intersecting_pairs(garment, garment_bvh)

    # Out-of-box and non-finite gates.
    lo = body.vertices.min(axis=0) - config.box_growth_m
    hi = body.vertices.max(axis=0) + config.box_growth_m
    outside = int(np.sum(~np.all((garment.vertices >= lo) & (garment.vertices <= hi), axis=1)))
    non_finite = int(np.sum(~np.isfinite(garment.vertices)))

    result = InspectionResult(
        body=body,
        garment=garment,
        config=config,
        sample_points=points,
        sample_kinds=kinds,
        sample_regions=regions,
        sample_sdf_m=sdf_vals,
        body_garment_intersections=body_garment_intersections,
        garment_self_intersections=garment_self_intersections,
        vertices_outside_box=outside,
        non_finite=non_finite,
        sign_disagreement_samples=disagreements,
    )

    min_clearance = float(sdf_vals.min()) if sdf_vals.size else 0.0
    result.passed, result.failing_gates = evaluate(
        result.gates,
        body_garment_intersecting=len(body_garment_intersections),
        garment_self_intersecting=len(garment_self_intersections),
        min_clearance_m=min_clearance,
        non_finite=non_finite,
        vertices_outside_box=outside,
    )
    return result


def _intersecting_pairs(body, garment, body_bvh, garment_bvh):
    pairs = candidate_triangle_pairs(body_bvh, garment_bvh)
    hits: List[Tuple[int, int]] = []
    bv = body.vertices
    bf = body.faces
    gv = garment.vertices
    gf = garment.faces
    for bi, gi in pairs:
        a, b, c = (bv[bf[bi, k]] for k in range(3))
        d, e, f = (gv[gf[gi, k]] for k in range(3))
        if tri_tri_intersect(a, b, c, d, e, f):
            hits.append((int(bi), int(gi)))
    return hits


def _self_intersecting_pairs(garment, bvh):
    pairs = self_candidate_pairs(bvh)
    v = garment.vertices
    f = garment.faces
    hits: List[Tuple[int, int]] = []
    for i, j in pairs:
        if i == j:
            continue
        shared = set(f[i].tolist()) & set(f[j].tolist())
        a, b, c = (v[f[i, k]] for k in range(3))
        d, e, f_ = (v[f[j, k]] for k in range(3))
        if not shared:
            improper = tri_tri_intersect(a, b, c, d, e, f_)
        else:
            # Adjacent pairs: intersection beyond the shared simplex only.
            sv = v[min(shared)] if len(shared) == 1 else None
            improper = adjacent_tri_tri_improper(a, b, c, d, e, f_, len(shared), sv)
        if improper:
            hits.append((int(i), int(j)))
    return hits
