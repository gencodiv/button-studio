"""The named, runnable ``dress-and-inspect`` pipeline.

This is the reproducible end-to-end fixture: resolve body → build garment →
deterministic geometric dress → inspect (gates + signed clearance + regions)
→ export (GLB + report). It runs with no randomness, no GPU, and no wall-clock
dependence; the report's digest is the reproducibility contract.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .body import make_mannequin
from .garment import GarmentSpec, build_garment
from .glb import clearance_to_color, write_glb
from .inspect import InspectConfig, InspectionResult, inspect
from .mesh import Mesh, ValidationError, validate_body, validate_garment
from .report import build_report, write_report


@dataclass
class DressInspectOutput:
    body: Mesh
    garment: Mesh
    result: InspectionResult
    report: dict
    report_path: str
    glb_path: str


def dress_and_inspect(
    out_dir: str,
    body: Optional[Mesh] = None,
    spec: Optional[GarmentSpec] = None,
    config: Optional[InspectConfig] = None,
    wall_time_iso: Optional[str] = None,
) -> DressInspectOutput:
    """Run the full pipeline and write ``report.json`` and ``dress.glb``."""
    spec = spec or GarmentSpec()
    config = config or InspectConfig()

    body = body if body is not None else make_mannequin()
    validate_body(body)  # fail-closed: refuse an invalid body

    garment = build_garment(body, spec)
    validate_garment(garment)

    result = inspect(body, garment, config)

    if spec.ease_mm < 0:
        vertex_distances = result.sample_sdf_m[result.sample_kinds == 0]
        if (vertex_distances > config.contact_tol_m).any():
            raise ValidationError("inward ease places garment vertices outside the body")

    os.makedirs(out_dir, exist_ok=True)
    glb_path = os.path.join(out_dir, "dress.glb")
    report_path = os.path.join(out_dir, "report.json")

    colors = clearance_to_color(result.sample_sdf_m[result.sample_kinds == 0])
    write_glb(garment, colors, body, glb_path)

    if wall_time_iso is None:
        wall_time_iso = datetime.now(timezone.utc).isoformat()
    report = build_report(
        body,
        garment,
        result,
        spec,
        export_paths={"glb": os.path.relpath(glb_path, out_dir)},
        wall_time_iso=wall_time_iso,
    )
    write_report(report, report_path)

    return DressInspectOutput(
        body=body,
        garment=garment,
        result=result,
        report=report,
        report_path=report_path,
        glb_path=glb_path,
    )
