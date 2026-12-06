"""Standalone external-mesh inspection with vertex and surface measurements."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .external_io import RegionDefinition, load_external_mesh, load_region_definitions
from .glb import clearance_to_color, write_glb
from .inspect import InspectConfig, InspectionResult, inspect
from .mesh import Mesh, ValidationError
from .report import write_report
from .units import m_to_mm

EXTERNAL_REPORT_SCHEMA = "button-studio-external-inspection/1"
GLB_EXTRAS_SCHEMA = "button-studio-fit-extras/1"


@dataclass
class ExternalInspectionOutput:
    body: Mesh
    garment: Mesh
    result: InspectionResult
    report: Dict[str, object]
    report_path: str
    glb_path: Optional[str]


def _vertex_summary(distances_mm: np.ndarray) -> Dict[str, object]:
    if distances_mm.size == 0:
        return {
            "min_mm": None,
            "median_mm": None,
            "p05_mm": None,
            "p95_mm": None,
            "max_mm": None,
        }
    return {
        "min_mm": float(np.min(distances_mm)),
        "median_mm": float(np.percentile(distances_mm, 50)),
        "p05_mm": float(np.percentile(distances_mm, 5)),
        "p95_mm": float(np.percentile(distances_mm, 95)),
        "max_mm": float(np.max(distances_mm)),
    }


def _region_summaries(
    garment: Mesh,
    definitions: List[RegionDefinition],
    vertex_distances_mm: np.ndarray,
    intersecting_garment_faces: set,
) -> Dict[str, Dict[str, object]]:
    summaries: Dict[str, Dict[str, object]] = {}
    for definition in definitions:
        indices = definition.vertex_indices
        distances = vertex_distances_mm[indices]
        member_vertices = set(int(index) for index in indices)
        surface_count = sum(
            1
            for face_index in intersecting_garment_faces
            if any(int(vertex) in member_vertices for vertex in garment.faces[face_index])
        )
        summary: Dict[str, object] = {
            "definition": definition.selector,
            "vertex_count": int(indices.size),
            "vertex_indices": [int(index) for index in indices],
            "penetration_vertex_count": int(np.sum(distances < 0.0)),
            "surface_intersection_count": int(surface_count),
        }
        summary.update(_vertex_summary(distances))
        summaries[definition.name] = summary
    return summaries


def _digest_payload(report: Dict[str, object]) -> str:
    payload = {
        key: value
        for key, value in report.items()
        if key not in ("exports", "provenance")
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _paths_alias(first: str, second: str) -> bool:
    if os.path.realpath(os.path.abspath(first)) == os.path.realpath(
        os.path.abspath(second)
    ):
        return True
    try:
        return os.path.samefile(first, second)
    except (FileNotFoundError, OSError):
        return False


def _validate_output_paths(
    body_path: str,
    garment_path: str,
    out_report: str,
    out_glb: Optional[str],
    regions_path: Optional[str],
) -> None:
    outputs = [out_report] + ([out_glb] if out_glb else [])
    inputs = [body_path, garment_path] + ([regions_path] if regions_path else [])
    for index, output in enumerate(outputs):
        for other in inputs + outputs[:index]:
            if _paths_alias(output, other):
                raise ValidationError(
                    f"output path {output!r} aliases input or another output {other!r}"
                )


def inspect_external_meshes(
    body_path: str,
    garment_path: str,
    unit: str,
    up_axis: str,
    out_report: str,
    regions_path: Optional[str] = None,
    out_glb: Optional[str] = None,
) -> ExternalInspectionOutput:
    """Inspect external files and write their report and optional GLB."""
    _validate_output_paths(body_path, garment_path, out_report, out_glb, regions_path)
    body, body_normalization = load_external_mesh(body_path, unit, up_axis, "body")
    garment, garment_normalization = load_external_mesh(
        garment_path, unit, up_axis, "garment"
    )
    definitions = (
        load_region_definitions(regions_path, garment) if regions_path else []
    )

    try:
        result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    except (OverflowError, TypeError) as exc:
        raise ValidationError(
            "external geometry exceeds reliable float64 intersection arithmetic"
        ) from exc
    vertex_distances_mm = m_to_mm(result.sample_sdf_m)
    pairs = result.body_garment_intersections
    intersecting_garment_faces = {garment_face for _, garment_face in pairs}
    intersecting_body_faces = {body_face for body_face, _ in pairs}
    regions = _region_summaries(
        garment, definitions, vertex_distances_mm, intersecting_garment_faces
    )

    report: Dict[str, object] = {
        "schema_version": EXTERNAL_REPORT_SCHEMA,
        "units": {
            "geometry": "metres",
            "clearance": "millimetres",
            "coordinate_frame": "y up, +z front",
        },
        "coordinate_normalization": {
            "body": body_normalization,
            "garment": garment_normalization,
        },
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
        },
        "measurement_conventions": {
            "gate_version": result.gates.version,
            "contact_tolerance_mm": m_to_mm(result.config.contact_tol_m),
            "vertex_sampling": "garment vertices only",
        },
        "vertex_clearance": {
            "sample_count": garment.n_vertices,
            "penetration_vertex_count": int(np.sum(vertex_distances_mm < 0.0)),
            "penetrating_vertex_indices": [
                int(index) for index in np.flatnonzero(result.sample_sdf_m < 0.0)
            ],
            "sign_disagreement_vertex_count": len(result.sign_disagreement_samples),
            **_vertex_summary(vertex_distances_mm),
        },
        "surface_intersections": {
            "method": "exact triangle-triangle intersection over the whole surfaces",
            "intersecting_triangle_pair_count": len(pairs),
            "intersecting_garment_triangle_count": len(intersecting_garment_faces),
            "intersecting_body_triangle_count": len(intersecting_body_faces),
            "triangle_pairs": [
                {"body_face": int(body_face), "garment_face": int(garment_face)}
                for body_face, garment_face in pairs
            ],
        },
        "regions": regions,
        "garment_self_intersecting_triangle_pairs": len(
            result.garment_self_intersections
        ),
        "vertices_outside_body_box": result.vertices_outside_box,
        "verdict": "pass" if result.passed else "fail",
        "failing_gates": sorted(result.failing_gates),
        "exports": {"glb": os.path.basename(out_glb) if out_glb else None},
    }
    report["provenance"] = {"digest": _digest_payload(report)}

    if out_glb:
        extras = {
            "schema_version": GLB_EXTRAS_SCHEMA,
            "units": {"clearance": "millimetres", "geometry": "metres"},
            "vertex_clearance_mm": [float(value) for value in vertex_distances_mm],
            "penetrating_vertex_indices": report["vertex_clearance"][
                "penetrating_vertex_indices"
            ],
            "surface_intersection_count": len(intersecting_garment_faces),
            "regions": regions,
        }
        glb_directory = os.path.dirname(os.path.abspath(out_glb))
        os.makedirs(glb_directory, exist_ok=True)
        write_glb(
            garment,
            clearance_to_color(result.sample_sdf_m),
            body,
            out_glb,
            garment_extras=extras,
        )

    report_directory = os.path.dirname(os.path.abspath(out_report))
    os.makedirs(report_directory, exist_ok=True)
    write_report(report, out_report)
    return ExternalInspectionOutput(
        body=body,
        garment=garment,
        result=result,
        report=report,
        report_path=out_report,
        glb_path=out_glb,
    )
