"""Human- and machine-readable report generation with a deterministic digest.

The report carries every stored value with its unit, separates collision
*guarantees* from *sampled* measurements, and lists failing samples and
triangle pairs so a failure is debuggable through the public interface.

The digest is computed over a canonical JSON serialisation of the
deterministic numeric payload (percentiles, gate counts, geometry hashes).
Wall-clock time and output paths are reported *outside* the hashed payload.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from .glb import COLOR_SCALE_MM
from .inspect import InspectionResult
from .mesh import Mesh
from .units import m_to_mm

SCHEMA_VERSION = "button-studio-report/1"


def _det_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def deterministic_payload(
    body: Mesh, garment: Mesh, result: InspectionResult
) -> Dict[str, Any]:
    """The subset of the report that is required to be byte-for-byte stable."""
    return {
        "body_sha256": body.sha256(),
        "garment_sha256": garment.sha256(),
        "n_body_vertices": body.n_vertices,
        "n_body_faces": body.n_faces,
        "n_garment_vertices": garment.n_vertices,
        "n_garment_faces": garment.n_faces,
        "n_samples": int(result.sample_sdf_m.size),
        "face_sample_scheme": result.config.face_sample_scheme,
        "clearance_mm": result.percentiles_mm(),
        "region_clearance_mm": result.region_report(),
        "classification": result.classification_counts(),
        "body_garment_intersecting_triangles": len(result.body_garment_intersections),
        "garment_self_intersecting_triangles": len(result.garment_self_intersections),
        "vertices_outside_body_box": result.vertices_outside_box,
        "non_finite_coordinates": result.non_finite,
        "sign_disagreement_samples": len(result.sign_disagreement_samples),
        "passed": result.passed,
        "failing_gates": sorted(result.failing_gates),
    }


def failing_sample_details(result: InspectionResult) -> list:
    """Debug detail for every penetrating / sign-disagreeing sample."""
    details = []
    for i in range(result.sample_sdf_m.size):
        sdf = float(result.sample_sdf_m[i])
        if sdf < 0.0 or i in result.sign_disagreement_samples:
            details.append(
                {
                    "sample_index": i,
                    "kind": "vertex" if result.sample_kinds[i] == 0 else "face-centroid",
                    "point_m": [float(x) for x in result.sample_points[i]],
                    "clearance_mm": float(m_to_mm(sdf)),
                }
            )
    return details


def build_report(
    body: Mesh,
    garment: Mesh,
    result: InspectionResult,
    garment_spec,
    export_paths: Dict[str, str],
    wall_time_iso: str = "",
) -> Dict[str, Any]:
    payload = deterministic_payload(body, garment, result)

    return {
        "schema_version": SCHEMA_VERSION,
        "units": {
            "geometry": "metres (y up, +z front)",
            "clearance": "millimetres",
            "landmark_input": "centimetres",
            "edge_length": "millimetres",
        },
        "coordinate_frame": "y up, +z front (glTF)",
        "body": {
            "name": body.name,
            "sha256": body.sha256(),
            "n_vertices": body.n_vertices,
            "n_faces": body.n_faces,
        },
        "garment": {
            "name": garment.name,
            "sha256": garment.sha256(),
            "n_vertices": garment.n_vertices,
            "n_faces": garment.n_faces,
            "producer": "deterministic-geometric-offset",
        },
        "placement": {
            "y_min_mm": garment_spec.y_min_mm,
            "y_max_mm": garment_spec.y_max_mm,
            "ease_mm": garment_spec.ease_mm,
        },
        "sampling": {
            "n_samples": int(result.sample_sdf_m.size),
            "face_sample_scheme": result.config.face_sample_scheme,
            "contact_tolerance_mm": m_to_mm(result.config.contact_tol_m),
            "note": (
                "Clearance is a SAMPLED measurement over garment vertices plus "
                "per-face barycentric samples. It is not a collision guarantee; "
                "see 'guarantees_vs_sampling'."
            ),
        },
        "clearance_mm": payload["clearance_mm"],
        "region_clearance_mm": payload["region_clearance_mm"],
        "classification": payload["classification"],
        "guarantees_vs_sampling": {
            "collision_guarantees": (
                "body_garment_intersecting_triangles and "
                "garment_self_intersecting_triangles are EXACT triangle-triangle "
                "intersection tests (Moeller 1997, reliable float64 same-side "
                "culling followed by exact rational plane/interval predicates) — they "
                "hold for the whole surface, not just sample points."
            ),
            "sampled_measurements": (
                "min_clearance_mm and the clearance percentiles are evaluated at "
                "a declared sample set. A penetration between sample points is "
                "caught by the collision gate if the surface is crossed, but is "
                "not visible to the clearance measurement unless a sample lands "
                "there."
            ),
        },
        "gates": {
            "version": result.gates.version,
            "body_garment_intersecting_triangles": payload[
                "body_garment_intersecting_triangles"
            ],
            "garment_self_intersecting_triangles": payload[
                "garment_self_intersecting_triangles"
            ],
            "min_clearance_mm": payload["clearance_mm"]["min"],
            "non_finite_coordinates": payload["non_finite_coordinates"],
            "vertices_outside_body_box": payload["vertices_outside_body_box"],
            "sign_disagreement_samples": payload["sign_disagreement_samples"],
            "verdict": "pass" if result.passed else "fail",
            "failing_gates": sorted(result.failing_gates),
        },
        "failures": {
            "penetrating_or_ambiguous_samples": failing_sample_details(result),
            "body_garment_intersections": [
                {"body_face": int(b), "garment_face": int(g)}
                for b, g in result.body_garment_intersections
            ],
            "garment_self_intersections": [
                {"face_a": int(a), "face_b": int(b)}
                for a, b in result.garment_self_intersections
            ],
        },
        "color_ramp": {
            "scale_mm": COLOR_SCALE_MM,
            "blue": "ease (positive clearance)",
            "white": "contact",
            "red": "penetration (negative clearance)",
        },
        "exports": export_paths,
        "provenance": {
            "digest": _det_hash(payload),
            "wall_time_iso": wall_time_iso,
        },
    }


def write_report(report: Dict[str, Any], path: str) -> None:
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=False, allow_nan=False)
        fh.write("\n")
