"""Explicit unit conventions for Button Studio.

Every measurement in Button Studio carries an explicit unit. There are no silent
conversions: values are converted exactly once, at the public boundary.

Conventions (see ``ADR.md``, "Units"):

* 3D geometry (body and garment vertices, signed distances) is stored in
  **metres**, in the glTF-native frame ``y up, +z front``.
* Pattern/panel coordinates and garment mesh edge lengths are expressed in
  **millimetres** at the public boundary, and converted to metres internally.
* Reports (clearance, seam gaps, girths, lengths) are expressed in
  **millimetres**.
* Body landmark *inputs* are expressed in **centimetres** (EN 13402-3 sizing).

This module defines the conversion factors as exact constants and helper
functions so that a scale is never written inline as a magic number.
"""

from __future__ import annotations

# Exact conversion factors (SI prefixes).
MILLI = 1e-3  # 1 millimetre in metres
CENTI = 1e-2  # 1 centimetre in metres

# Named helpers kept intentionally verbose at call sites for auditability.


def mm_to_m(value: float) -> float:
    """Convert a length in millimetres to metres."""
    return value * MILLI


def m_to_mm(value: float) -> float:
    """Convert a length in metres to millimetres."""
    return value / MILLI


def cm_to_m(value: float) -> float:
    """Convert a length in centimetres to metres."""
    return value * CENTI


def m_to_cm(value: float) -> float:
    """Convert a length in metres to centimetres."""
    return value / CENTI


#: Float comparison tolerance for geometric checks, in metres (1 nanometre).
#: Distances smaller than this are treated as "on the surface" (contact).
GEOMETRIC_TOLERANCE_M = 1e-9

#: Tolerance used when comparing reported clearance against analytic values
#: in tests, in metres (0.001 mm). Documented in ADR.md.
REPORT_TOLERANCE_MM = 1e-3
