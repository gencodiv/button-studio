"""Button Studio — a deterministic signed-distance gauge for 3D garment fitting.

Button Studio answers one question reproducibly: *does a given garment fit a
given body, and by how much?* "Fit" is a pure geometry measurement — the
signed distance from a closed body surface to a garment surface (positive =
ease, zero = contact, negative = penetration) — computed in-process with
numpy, no GPU, no cloth solver, no fabric parameters.

This module provides the measurement instrument: the signed-distance gauge
over a closed, outward-oriented body mesh, the fail-closed body contract, and
a deterministic synthetic mannequin. The dress-and-inspect pipeline that
consumes these is layered on top.

See ``ADR.md`` for the design rationale and the public primary sources.
"""

from .body import make_mannequin
from .mesh import Mesh, ValidationError, validate_body, validate_garment
from .sdf import SignedDistanceField

__version__ = "0.1.0"

__all__ = [
    "Mesh",
    "ValidationError",
    "validate_body",
    "validate_garment",
    "SignedDistanceField",
    "make_mannequin",
    "__version__",
]
