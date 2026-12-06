"""Button Studio — a deterministic signed-distance gauge for 3D garment fitting.

Button Studio answers one question reproducibly: *does a given garment fit a
given body, and by how much?* "Fit" is a pure geometry measurement — the
signed distance from a closed body surface to a garment surface (positive =
ease, zero = contact, negative = penetration) — computed in-process with
numpy, no GPU, no cloth solver, no fabric parameters.

See ``ADR.md`` for the design rationale and the public primary sources.
"""

from .body import make_mannequin
from .external import ExternalInspectionOutput, inspect_external_meshes
from .external_io import load_external_mesh, load_region_definitions, normalize_coordinates
from .garment import GarmentSpec, build_garment
from .grade import (
    GradeComparisonOutput,
    GradeSize,
    compare_grades,
    load_grade_manifest,
    parse_paired_size,
)
from .inspect import InspectConfig, InspectionResult, inspect
from .mesh import Mesh, ValidationError, validate_body, validate_garment
from .pipeline import DressInspectOutput, dress_and_inspect
from .sdf import SignedDistanceField

__version__ = "0.2.0"

__all__ = [
    "Mesh",
    "ValidationError",
    "validate_body",
    "validate_garment",
    "SignedDistanceField",
    "InspectConfig",
    "InspectionResult",
    "inspect",
    "GarmentSpec",
    "build_garment",
    "make_mannequin",
    "dress_and_inspect",
    "DressInspectOutput",
    "ExternalInspectionOutput",
    "inspect_external_meshes",
    "load_external_mesh",
    "load_region_definitions",
    "normalize_coordinates",
    "GradeSize",
    "GradeComparisonOutput",
    "compare_grades",
    "load_grade_manifest",
    "parse_paired_size",
    "__version__",
]
