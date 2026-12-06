"""Multi-size graded fit comparison.

A *grade* compares the same garment design across several sizes (for example
S, M, L, XL) against one or more bodies. Every size runs through the existing
external inspection pipeline unchanged — loading and coordinate normalization,
signed-distance clearance, exact surface-intersection guarantees, region
metrics, and the frozen acceptance gates — and the comparison only aggregates
those per-size results. No measurement is redefined here.

The comparison report is deterministic: per-size metrics and gate verdicts,
the worst (least-clearance) region of each size, consecutive size-to-size
deltas, and an overall pass/fail. Its digest is computed over the canonical
JSON payload exactly like the single-size reports.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .external import ExternalInspectionOutput, _paths_alias, inspect_external_meshes
from .mesh import ValidationError
from .report import write_report

GRADE_MANIFEST_SCHEMA = "button-studio-grade-manifest/1"
GRADE_COMPARISON_SCHEMA = "button-studio-grade-comparison/1"

_UNITS = ("m", "cm", "mm")
_UP_AXES = ("y", "z")
_ENTRY_KEYS = {"size", "body", "garment", "unit", "units", "up_axis", "regions"}
_MANIFEST_KEYS = {"schema_version", "sizes", "unit", "units", "up_axis", "regions"}


@dataclass(frozen=True)
class GradeSize:
    """One graded size: a body/garment pair in declared units and up-axis."""

    size: str
    body: str
    garment: str
    unit: str
    up_axis: str
    regions: Optional[str] = None


@dataclass
class GradeComparisonOutput:
    """Per-size inspection outputs plus the aggregated comparison report."""

    entries: List[ExternalInspectionOutput]
    report: Dict[str, object]
    passed: bool


def _validate_size_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("size name must be a non-empty string")
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise ValidationError(
            f"size name {name!r} must not contain path separators or be '.'/'..'"
        )
    return name


def _validate_unit(unit: object, context: str) -> str:
    if not isinstance(unit, str) or unit not in _UNITS:
        raise ValidationError(
            f"{context}: unknown unit {unit!r}; expected one of {list(_UNITS)}"
        )
    return unit


def _validate_up_axis(up_axis: object, context: str) -> str:
    if not isinstance(up_axis, str) or up_axis not in _UP_AXES:
        raise ValidationError(
            f"{context}: unknown up axis {up_axis!r}; expected one of {list(_UP_AXES)}"
        )
    return up_axis


def _unit_with_alias(entry: Dict[str, object], context: str) -> Optional[object]:
    unit = entry.get("unit")
    alias = entry.get("units")
    if unit is not None and alias is not None and unit != alias:
        raise ValidationError(
            f"{context}: 'unit' and 'units' disagree ({unit!r} vs {alias!r})"
        )
    return unit if unit is not None else alias


def _validate_sizes(sizes: Sequence[GradeSize]) -> None:
    if not sizes:
        raise ValidationError("grade comparison needs at least one size")
    names = set()
    for entry in sizes:
        if not isinstance(entry, GradeSize):
            raise ValidationError("grade comparison entries must be GradeSize objects")
        _validate_size_name(entry.size)
        if entry.size in names:
            raise ValidationError(f"duplicate size name {entry.size!r}")
        names.add(entry.size)
        if not isinstance(entry.body, str) or not entry.body:
            raise ValidationError(f"size {entry.size!r} needs a non-empty body path")
        if not isinstance(entry.garment, str) or not entry.garment:
            raise ValidationError(f"size {entry.size!r} needs a non-empty garment path")
        _validate_unit(entry.unit, f"size {entry.size!r}")
        _validate_up_axis(entry.up_axis, f"size {entry.size!r}")
        if entry.regions is not None and (
            not isinstance(entry.regions, str) or not entry.regions
        ):
            raise ValidationError(
                f"size {entry.size!r}: regions must be a non-empty path or None"
            )


def load_grade_manifest(path: str) -> List[GradeSize]:
    """Load and validate a grade manifest JSON file.

    Relative ``body``, ``garment``, and ``regions`` paths resolve against the
    manifest's directory. Top-level ``unit``/``up_axis``/``regions`` act as
    defaults for entries that omit them; ``units`` is accepted as an alias of
    ``unit``. Every rejection is a typed :class:`ValidationError`.
    """
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{path}: grade manifest is not valid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{path}: invalid grade manifest JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path}: grade manifest root must be an object")
    unknown = set(data) - _MANIFEST_KEYS
    if unknown:
        raise ValidationError(
            f"{path}: unknown grade manifest key(s) {sorted(unknown)}"
        )
    schema = data.get("schema_version", GRADE_MANIFEST_SCHEMA)
    if schema != GRADE_MANIFEST_SCHEMA:
        raise ValidationError(
            f"{path}: unsupported grade manifest schema {schema!r} "
            f"(expected {GRADE_MANIFEST_SCHEMA!r})"
        )
    entries = data.get("sizes")
    if not isinstance(entries, list) or not entries:
        raise ValidationError(f"{path}: grade manifest needs a non-empty 'sizes' list")

    default_unit = _unit_with_alias(data, path)
    if default_unit is not None:
        default_unit = _validate_unit(default_unit, f"{path}: default unit")
    default_up_axis = data.get("up_axis")
    if default_up_axis is not None:
        default_up_axis = _validate_up_axis(default_up_axis, f"{path}: default up_axis")
    default_regions = data.get("regions")
    if default_regions is not None and (
        not isinstance(default_regions, str) or not default_regions
    ):
        raise ValidationError(f"{path}: default regions must be a non-empty path")
    base = os.path.dirname(os.path.realpath(path))

    def resolve(value: str) -> str:
        return value if os.path.isabs(value) else os.path.join(base, value)

    sizes: List[GradeSize] = []
    names = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValidationError(f"{path}: size {index} must be an object")
        unknown = set(entry) - _ENTRY_KEYS
        if unknown:
            raise ValidationError(
                f"{path}: size {index} has unknown key(s) {sorted(unknown)}"
            )
        name = _validate_size_name(entry.get("size"))
        if name in names:
            raise ValidationError(f"{path}: duplicate size name {name!r}")
        names.add(name)
        body = entry.get("body")
        garment = entry.get("garment")
        if not isinstance(body, str) or not body:
            raise ValidationError(f"{path}: size {name!r} needs a non-empty body path")
        if not isinstance(garment, str) or not garment:
            raise ValidationError(
                f"{path}: size {name!r} needs a non-empty garment path"
            )
        unit = _unit_with_alias(entry, f"{path}: size {name!r}")
        if unit is None:
            unit = default_unit
        if unit is None:
            raise ValidationError(
                f"{path}: size {name!r} needs 'unit' (or a manifest default)"
            )
        unit = _validate_unit(unit, f"{path}: size {name!r}")
        up_axis = entry.get("up_axis", default_up_axis)
        if up_axis is None:
            raise ValidationError(
                f"{path}: size {name!r} needs 'up_axis' (or a manifest default)"
            )
        up_axis = _validate_up_axis(up_axis, f"{path}: size {name!r}")
        regions = entry.get("regions", default_regions)
        if regions is not None and (not isinstance(regions, str) or not regions):
            raise ValidationError(
                f"{path}: size {name!r}: regions must be a non-empty path"
            )
        sizes.append(
            GradeSize(
                size=name,
                body=resolve(body),
                garment=resolve(garment),
                unit=unit,
                up_axis=up_axis,
                regions=resolve(regions) if regions is not None else None,
            )
        )
    return sizes


def parse_paired_size(
    text: str, unit: str, up_axis: str, regions: Optional[str] = None
) -> GradeSize:
    """Parse one ``NAME=BODY:GARMENT`` CLI argument into a :class:`GradeSize`.

    The first ``=`` separates the size name; the first ``:`` after it separates
    the body path from the garment path.
    """
    if not isinstance(text, str) or "=" not in text:
        raise ValidationError(
            f"invalid --size {text!r}; expected NAME=BODY:GARMENT"
        )
    name, _, rest = text.partition("=")
    name = _validate_size_name(name)
    if ":" not in rest:
        raise ValidationError(
            f"invalid --size {text!r}; expected NAME=BODY:GARMENT"
        )
    body, _, garment = rest.partition(":")
    if not body or not garment:
        raise ValidationError(
            f"invalid --size {text!r}; body and garment paths must be non-empty"
        )
    return GradeSize(
        size=name,
        body=body,
        garment=garment,
        unit=_validate_unit(unit, f"size {name!r}"),
        up_axis=_validate_up_axis(up_axis, f"size {name!r}"),
        regions=regions,
    )


def _worst_region(regions: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Region with the smallest minimum clearance; ties keep report order."""
    worst_name: Optional[str] = None
    worst_min: Optional[float] = None
    for name, summary in regions.items():
        minimum = summary["min_mm"]
        if minimum is None:
            continue
        if worst_min is None or minimum < worst_min:
            worst_name = name
            worst_min = minimum
    if worst_name is None:
        return None
    return {"name": worst_name, "min_mm": worst_min}


def _size_entry(
    spec: GradeSize, out: ExternalInspectionOutput
) -> Dict[str, object]:
    report = out.report
    clearance = report["vertex_clearance"]
    intersections = report["surface_intersections"]
    regions = report["regions"]
    return {
        "size": spec.size,
        "verdict": report["verdict"],
        "failing_gates": report["failing_gates"],
        "body": report["body"],
        "garment": report["garment"],
        "vertex_clearance": {
            "sample_count": clearance["sample_count"],
            "penetration_vertex_count": clearance["penetration_vertex_count"],
            "min_mm": clearance["min_mm"],
            "median_mm": clearance["median_mm"],
            "p05_mm": clearance["p05_mm"],
            "p95_mm": clearance["p95_mm"],
            "max_mm": clearance["max_mm"],
        },
        "surface_intersection_pair_count": intersections[
            "intersecting_triangle_pair_count"
        ],
        "intersecting_garment_triangle_count": intersections[
            "intersecting_garment_triangle_count"
        ],
        "garment_self_intersecting_triangle_pairs": report[
            "garment_self_intersecting_triangle_pairs"
        ],
        "vertices_outside_body_box": report["vertices_outside_body_box"],
        "worst_region": _worst_region(regions),
        "regions": {
            name: {
                "vertex_count": summary["vertex_count"],
                "penetration_vertex_count": summary["penetration_vertex_count"],
                "surface_intersection_count": summary["surface_intersection_count"],
                "min_mm": summary["min_mm"],
                "median_mm": summary["median_mm"],
                "max_mm": summary["max_mm"],
            }
            for name, summary in regions.items()
        },
        "report_digest": report["provenance"]["digest"],
        "report_file": os.path.basename(out.report_path),
    }


def _delta_entries(entries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    deltas: List[Dict[str, object]] = []
    for first, second in zip(entries, entries[1:]):
        a = first["vertex_clearance"]
        b = second["vertex_clearance"]
        deltas.append(
            {
                "from": first["size"],
                "to": second["size"],
                "min_clearance_delta_mm": b["min_mm"] - a["min_mm"],
                "median_clearance_delta_mm": b["median_mm"] - a["median_mm"],
                "penetration_vertex_count_delta": (
                    b["penetration_vertex_count"] - a["penetration_vertex_count"]
                ),
                "surface_intersection_pair_count_delta": (
                    second["surface_intersection_pair_count"]
                    - first["surface_intersection_pair_count"]
                ),
                "garment_self_intersection_pair_count_delta": (
                    second["garment_self_intersecting_triangle_pairs"]
                    - first["garment_self_intersecting_triangle_pairs"]
                ),
            }
        )
    return deltas


def _comparison_digest(report: Dict[str, object]) -> str:
    payload = {key: value for key, value in report.items() if key != "provenance"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_grade_paths(
    sizes: Sequence[GradeSize],
    out_dir: str,
    *,
    write_glb: bool = False,
    comparison_path: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> None:
    """Refuse any output path that aliases any input path or another output.

    Checked upfront before the first file write so an invalid configuration
    never overwrites a manifest, another size's input, or a requested output.
    """
    inputs: List[str] = []
    if manifest_path is not None:
        inputs.append(manifest_path)
    for spec in sizes:
        inputs.append(spec.body)
        inputs.append(spec.garment)
        if spec.regions is not None:
            inputs.append(spec.regions)

    outputs: List[str] = []
    for spec in sizes:
        outputs.append(os.path.join(out_dir, f"size-{spec.size}.report.json"))
        if write_glb:
            outputs.append(os.path.join(out_dir, f"size-{spec.size}.glb"))
    if comparison_path is not None:
        outputs.append(comparison_path)

    for out_path in outputs:
        for in_path in inputs:
            if _paths_alias(out_path, in_path):
                raise ValidationError(
                    f"output path {out_path!r} aliases input path {in_path!r}"
                )
    for i, first in enumerate(outputs):
        for second in outputs[i + 1 :]:
            if _paths_alias(first, second):
                raise ValidationError(
                    f"output path {first!r} aliases output path {second!r}"
                )


def compare_grades(
    sizes: Sequence[GradeSize],
    out_dir: str,
    *,
    write_glb: bool = False,
    manifest_path: Optional[str] = None,
) -> GradeComparisonOutput:
    """Inspect every size and aggregate a deterministic comparison report.

    Each size writes ``size-<name>.report.json`` (and optionally
    ``size-<name>.glb``) into ``out_dir`` through the unchanged external
    inspection pipeline. All input and per-size output paths are checked for
    collisions before the first write. The returned report carries per-size
    metrics and gate verdicts, worst regions, consecutive size-to-size deltas,
    and an overall pass/fail; it is not written to disk here (the caller
    decides).
    """
    sizes = list(sizes)
    _validate_sizes(sizes)
    _validate_grade_paths(
        sizes, out_dir, write_glb=write_glb, manifest_path=manifest_path
    )
    os.makedirs(out_dir, exist_ok=True)

    entries: List[ExternalInspectionOutput] = []
    for spec in sizes:
        report_path = os.path.join(out_dir, f"size-{spec.size}.report.json")
        glb_path = (
            os.path.join(out_dir, f"size-{spec.size}.glb") if write_glb else None
        )
        entries.append(
            inspect_external_meshes(
                body_path=spec.body,
                garment_path=spec.garment,
                unit=spec.unit,
                up_axis=spec.up_axis,
                out_report=report_path,
                regions_path=spec.regions,
                out_glb=glb_path,
            )
        )

    size_entries = [_size_entry(spec, out) for spec, out in zip(sizes, entries)]
    failing_sizes = [
        entry["size"] for entry in size_entries if entry["verdict"] != "pass"
    ]
    passed = not failing_sizes
    report: Dict[str, object] = {
        "schema_version": GRADE_COMPARISON_SCHEMA,
        "units": {"geometry": "metres", "clearance": "millimetres"},
        "sizes": size_entries,
        "deltas": _delta_entries(size_entries),
        "overall": {
            "passed": passed,
            "size_count": len(size_entries),
            "passed_count": len(size_entries) - len(failing_sizes),
            "failing_sizes": failing_sizes,
        },
    }
    report["provenance"] = {"digest": _comparison_digest(report)}
    return GradeComparisonOutput(entries=entries, report=report, passed=passed)


def validate_comparison_path(
    path: str,
    sizes: Sequence[GradeSize],
    out_dir: str,
    *,
    write_glb: bool = False,
    manifest_path: Optional[str] = None,
) -> None:
    """Refuse a comparison output path that aliases any input or output."""
    _validate_grade_paths(
        sizes,
        out_dir,
        write_glb=write_glb,
        comparison_path=path,
        manifest_path=manifest_path,
    )


def write_comparison_report(
    report: Dict[str, object],
    path: str,
    sizes: Sequence[GradeSize],
    out_dir: str,
    *,
    write_glb: bool = False,
    manifest_path: Optional[str] = None,
) -> None:
    """Write the comparison JSON with the same alias protection as the inputs."""
    validate_comparison_path(
        path,
        sizes,
        out_dir,
        write_glb=write_glb,
        manifest_path=manifest_path,
    )
    directory = os.path.dirname(os.path.realpath(path))
    os.makedirs(directory, exist_ok=True)
    write_report(report, path)
