"""Multi-size graded fit comparison: library API and CLI contract."""

import json
import math
import os
import subprocess
import sys

import pytest

from button_studio.external import inspect_external_meshes
from button_studio.grade import (
    GRADE_COMPARISON_SCHEMA,
    GradeSize,
    compare_grades,
    load_grade_manifest,
    parse_paired_size,
)
from button_studio.mesh import ValidationError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
EXAMPLES = os.path.join(REPO, "examples")


def _run(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "button_studio", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )


def _write_box_obj(path, half_mm):
    """Outward-oriented box in mm/Z-up, same topology as the shipped examples."""
    h = float(half_mm)
    corners = [
        (-h, h, -h), (h, h, -h), (h, h, h), (-h, h, h),
        (-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h),
    ]
    faces = [
        (1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
        (3, 4, 8), (3, 8, 7), (1, 5, 8), (1, 8, 4), (2, 3, 7), (2, 7, 6),
    ]
    lines = [f"v {x:g} {y:g} {z:g}" for x, y, z in corners]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def _example_sizes():
    return load_grade_manifest(os.path.join(EXAMPLES, "grade_manifest.json"))


def test_manifest_loads_example_sizes():
    sizes = _example_sizes()
    assert [s.size for s in sizes] == ["S", "M", "L"]
    assert all(s.unit == "mm" and s.up_axis == "z" for s in sizes)
    assert all(os.path.isabs(s.body) and os.path.isfile(s.body) for s in sizes)
    assert all(s.regions and os.path.isfile(s.regions) for s in sizes)


def test_compare_grades_example_sizes_pass_with_exact_clearances(tmp_path):
    out = compare_grades(_example_sizes(), str(tmp_path / "grade"))
    assert out.passed
    report = out.report
    assert report["schema_version"] == GRADE_COMPARISON_SCHEMA
    assert report["overall"] == {
        "passed": True,
        "size_count": 3,
        "passed_count": 3,
        "failing_sizes": [],
    }
    expected_min = [math.sqrt(3.0) * offset for offset in (5.0, 10.0, 15.0)]
    for entry, expected in zip(report["sizes"], expected_min):
        assert entry["verdict"] == "pass"
        assert entry["failing_gates"] == []
        assert entry["vertex_clearance"]["min_mm"] == pytest.approx(expected, abs=1e-9)
        assert entry["vertex_clearance"]["penetration_vertex_count"] == 0
        assert entry["surface_intersection_pair_count"] == 0
        assert entry["garment_self_intersecting_triangle_pairs"] == 0
        # Both regions tie at the same minimum; report order breaks the tie.
        assert entry["worst_region"]["name"] == "lower"
        assert entry["worst_region"]["min_mm"] == pytest.approx(expected, abs=1e-9)
        assert os.path.isfile(os.path.join(str(tmp_path / "grade"), entry["report_file"]))
    for delta, expected in zip(report["deltas"], expected_min[1:]):
        assert delta["min_clearance_delta_mm"] == pytest.approx(
            expected - (expected - math.sqrt(3.0) * 5.0), abs=1e-9
        )
        assert delta["penetration_vertex_count_delta"] == 0
        assert delta["surface_intersection_pair_count_delta"] == 0
    assert [(d["from"], d["to"]) for d in report["deltas"]] == [("S", "M"), ("M", "L")]


def test_per_size_reports_reuse_the_external_pipeline(tmp_path):
    sizes = _example_sizes()
    out = compare_grades(sizes, str(tmp_path / "grade"))
    for spec, entry in zip(sizes, out.entries):
        standalone = inspect_external_meshes(
            body_path=spec.body,
            garment_path=spec.garment,
            unit=spec.unit,
            up_axis=spec.up_axis,
            out_report=str(tmp_path / f"standalone-{spec.size}.json"),
            regions_path=spec.regions,
        )
        assert entry.report["provenance"]["digest"] == standalone.report["provenance"]["digest"]
        assert entry.report["verdict"] == standalone.report["verdict"]


def test_compare_grades_failing_size_fails_overall(tmp_path):
    body = tmp_path / "body.obj"
    good = tmp_path / "good.obj"
    bad = tmp_path / "bad.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(good, 1005.0)
    _write_box_obj(bad, 995.0)  # garment inside the body: penetration, no crossing
    sizes = [
        GradeSize("S", str(body), str(good), "mm", "z"),
        GradeSize("M", str(body), str(bad), "mm", "z"),
    ]
    out = compare_grades(sizes, str(tmp_path / "grade"))
    assert not out.passed
    assert out.report["overall"]["passed"] is False
    assert out.report["overall"]["failing_sizes"] == ["M"]
    assert out.report["overall"]["passed_count"] == 1
    failing = out.report["sizes"][1]
    assert failing["verdict"] == "fail"
    assert "min_clearance" in failing["failing_gates"]
    assert failing["vertex_clearance"]["penetration_vertex_count"] == 8
    assert failing["vertex_clearance"]["min_mm"] == pytest.approx(-5.0, abs=1e-9)
    assert failing["surface_intersection_pair_count"] == 0
    delta = out.report["deltas"][0]
    assert delta["penetration_vertex_count_delta"] == 8
    assert delta["min_clearance_delta_mm"] == pytest.approx(-5.0 - math.sqrt(3.0) * 5.0, abs=1e-9)


def test_comparison_report_is_deterministic(tmp_path):
    sizes = _example_sizes()
    a = compare_grades(sizes, str(tmp_path / "a"))
    b = compare_grades(sizes, str(tmp_path / "b"))
    assert a.report == b.report
    assert a.report["provenance"]["digest"] == b.report["provenance"]["digest"]


def test_duplicate_size_names_rejected(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)
    sizes = [
        GradeSize("S", str(body), str(garment), "mm", "z"),
        GradeSize("S", str(body), str(garment), "mm", "z"),
    ]
    with pytest.raises(ValidationError, match="duplicate size name"):
        compare_grades(sizes, str(tmp_path / "grade"))


def test_empty_size_list_rejected(tmp_path):
    with pytest.raises(ValidationError, match="at least one size"):
        compare_grades([], str(tmp_path / "grade"))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.pop("sizes"), "non-empty 'sizes'"),
        (lambda d: d.update(sizes=[]), "non-empty 'sizes'"),
        (lambda d: d.update(sizes=[[]]), "must be an object"),
        (lambda d: d["sizes"][0].pop("body"), "non-empty body path"),
        (lambda d: d["sizes"][0].pop("garment"), "non-empty garment path"),
        (lambda d: d["sizes"][0].update(extra=1), "unknown key"),
        (lambda d: d["sizes"][0].update(unit="yards"), "unknown unit"),
        (lambda d: d["sizes"][0].update(up_axis="x"), "unknown up axis"),
        (lambda d: d["sizes"][0].update(size="M"), "duplicate size name"),
        (lambda d: d["sizes"][0].update(size="a/b"), "path separators"),
        (lambda d: d["sizes"][0].update(size="."), "'.'/'..'"),
        (lambda d: d["sizes"][0].update(size=""), "non-empty string"),
        (lambda d: d.update(schema_version="other/9"), "unsupported grade manifest schema"),
        (lambda d: d.update(unit="cm", units="mm"), "disagree"),
        (lambda d: d.update(unknown=1), "unknown grade manifest key"),
    ],
)
def test_manifest_validation_is_typed(tmp_path, mutate, message):
    with open(os.path.join(EXAMPLES, "grade_manifest.json")) as handle:
        data = json.load(handle)
    mutate(data)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match=message):
        load_grade_manifest(str(path))


def test_manifest_missing_unit_without_default_is_typed(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sizes": [{"size": "S", "body": "b.obj", "garment": "g.obj"}]}))
    with pytest.raises(ValidationError, match="needs 'unit'"):
        load_grade_manifest(str(path))
    path.write_text(
        json.dumps({"sizes": [{"size": "S", "body": "b.obj", "garment": "g.obj", "unit": "mm"}]})
    )
    with pytest.raises(ValidationError, match="needs 'up_axis'"):
        load_grade_manifest(str(path))


def test_manifest_invalid_json_and_root_are_typed(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{not json")
    with pytest.raises(ValidationError, match="invalid grade manifest JSON"):
        load_grade_manifest(str(path))
    path.write_text("[]")
    with pytest.raises(ValidationError, match="root must be an object"):
        load_grade_manifest(str(path))


def test_manifest_relative_paths_resolve_against_manifest_dir(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    _write_box_obj(nested / "body.obj", 1000.0)
    _write_box_obj(nested / "garment.obj", 1005.0)
    (nested / "manifest.json").write_text(
        json.dumps(
            {
                "unit": "mm",
                "up_axis": "z",
                "sizes": [{"size": "S", "body": "body.obj", "garment": "garment.obj"}],
            }
        )
    )
    sizes = load_grade_manifest(str(nested / "manifest.json"))
    assert sizes[0].body == str(nested / "body.obj")
    out = compare_grades(sizes, str(tmp_path / "grade"))
    assert out.passed


def test_manifest_units_alias_and_entry_override(tmp_path):
    _write_box_obj(tmp_path / "body.obj", 1000.0)
    _write_box_obj(tmp_path / "garment.obj", 1005.0)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "units": "mm",
                "up_axis": "z",
                "sizes": [
                    {"size": "S", "body": "body.obj", "garment": "garment.obj"},
                    {
                        "size": "M",
                        "body": "body.obj",
                        "garment": "garment.obj",
                        "unit": "mm",
                        "up_axis": "z",
                    },
                ],
            }
        )
    )
    sizes = load_grade_manifest(str(path))
    assert [s.unit for s in sizes] == ["mm", "mm"]
    assert compare_grades(sizes, str(tmp_path / "grade")).passed


@pytest.mark.parametrize(
    "text, message",
    [
        ("S body.obj", "NAME=BODY:GARMENT"),
        ("S=body.obj", "NAME=BODY:GARMENT"),
        ("=body.obj:garment.obj", "non-empty string"),
        ("S=:garment.obj", "non-empty"),
        ("S=body.obj:", "non-empty"),
    ],
)
def test_parse_paired_size_rejects_malformed(text, message):
    with pytest.raises(ValidationError, match=message):
        parse_paired_size(text, "mm", "z")


def test_parse_paired_size_valid():
    spec = parse_paired_size("XL=body.obj:garment.obj", "mm", "z", "regions.json")
    assert spec == GradeSize("XL", "body.obj", "garment.obj", "mm", "z", "regions.json")


def test_cli_grade_compare_manifest_passes(tmp_path):
    out_dir = tmp_path / "grade"
    comparison = tmp_path / "comparison.json"
    proc = _run(
        "grade-compare",
        "--manifest", os.path.join(EXAMPLES, "grade_manifest.json"),
        "--out-dir", str(out_dir),
        "--json", str(comparison),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "overall: PASS" in proc.stdout
    for name in ("S", "M", "L"):
        assert f"{name}" in proc.stdout
        assert (out_dir / f"size-{name}.report.json").is_file()
    data = json.loads(comparison.read_text())
    assert data["schema_version"] == GRADE_COMPARISON_SCHEMA
    assert data["overall"]["passed"] is True
    assert [s["size"] for s in data["sizes"]] == ["S", "M", "L"]
    assert data["sizes"][0]["vertex_clearance"]["min_mm"] == pytest.approx(
        math.sqrt(3.0) * 5.0, abs=1e-9
    )


def test_cli_grade_compare_failing_size_exits_nonzero(tmp_path):
    body = tmp_path / "body.obj"
    good = tmp_path / "good.obj"
    bad = tmp_path / "bad.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(good, 1005.0)
    _write_box_obj(bad, 995.0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "unit": "mm",
                "up_axis": "z",
                "sizes": [
                    {"size": "S", "body": str(body), "garment": str(good)},
                    {"size": "M", "body": str(body), "garment": str(bad)},
                ],
            }
        )
    )
    proc = _run(
        "grade-compare",
        "--manifest", str(manifest),
        "--out-dir", str(tmp_path / "grade"),
        "--json", str(tmp_path / "comparison.json"),
    )
    assert proc.returncode == 1
    assert "overall: FAIL" in proc.stdout
    assert "min_clearance" in proc.stdout
    data = json.loads((tmp_path / "comparison.json").read_text())
    assert data["overall"]["failing_sizes"] == ["M"]


def test_cli_grade_compare_paired_sizes(tmp_path):
    body = tmp_path / "body.obj"
    small = tmp_path / "small.obj"
    large = tmp_path / "large.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(small, 1005.0)
    _write_box_obj(large, 1015.0)
    proc = _run(
        "grade-compare",
        "--size", f"S={body}:{small}",
        "--size", f"L={body}:{large}",
        "--unit", "mm",
        "--up-axis", "z",
        "--out-dir", str(tmp_path / "grade"),
        "--json", str(tmp_path / "comparison.json"),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "overall: PASS" in proc.stdout
    data = json.loads((tmp_path / "comparison.json").read_text())
    assert [s["size"] for s in data["sizes"]] == ["S", "L"]
    assert data["deltas"][0]["min_clearance_delta_mm"] == pytest.approx(
        math.sqrt(3.0) * 10.0, abs=1e-9
    )


def test_cli_grade_compare_rejects_malformed_size(tmp_path):
    proc = _run(
        "grade-compare",
        "--size", "S body.obj garment.obj",
        "--unit", "mm",
        "--up-axis", "z",
        "--out-dir", str(tmp_path / "grade"),
    )
    assert proc.returncode == 1
    assert "FAIL:" in proc.stdout
    assert "NAME=BODY:GARMENT" in proc.stdout


def test_cli_grade_compare_rejects_duplicate_paired_names(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)
    proc = _run(
        "grade-compare",
        "--size", f"S={body}:{garment}",
        "--size", f"S={body}:{garment}",
        "--unit", "mm",
        "--up-axis", "z",
        "--out-dir", str(tmp_path / "grade"),
    )
    assert proc.returncode == 1
    assert "duplicate size name" in proc.stdout


def test_cli_grade_compare_rejects_manifest_and_size_together(tmp_path):
    proc = _run(
        "grade-compare",
        "--manifest", os.path.join(EXAMPLES, "grade_manifest.json"),
        "--size", "S=body.obj:garment.obj",
        "--unit", "mm",
        "--up-axis", "z",
    )
    assert proc.returncode == 1
    assert "either --manifest or --size" in proc.stdout


def test_cli_grade_compare_requires_manifest_or_size():
    proc = _run("grade-compare")
    assert proc.returncode == 1
    assert "needs --manifest or at least one --size" in proc.stdout


def test_cli_grade_compare_manifest_rejects_size_mode_flags():
    proc = _run(
        "grade-compare",
        "--manifest", os.path.join(EXAMPLES, "grade_manifest.json"),
        "--unit", "mm",
    )
    assert proc.returncode == 1
    assert "apply to --size inputs only" in proc.stdout


def test_cli_grade_compare_paired_size_requires_unit_and_up_axis(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)
    proc = _run(
        "grade-compare",
        "--size", f"S={body}:{garment}",
        "--out-dir", str(tmp_path / "grade"),
    )
    assert proc.returncode == 1
    assert "--unit and --up-axis" in proc.stdout


def test_cli_grade_compare_missing_file_is_typed(tmp_path):
    proc = _run(
        "grade-compare",
        "--manifest", str(tmp_path / "missing.json"),
    )
    assert proc.returncode == 1
    assert "FAIL:" in proc.stdout


def test_cli_grade_compare_json_cannot_alias_input(tmp_path):
    proc = _run(
        "grade-compare",
        "--manifest", os.path.join(EXAMPLES, "grade_manifest.json"),
        "--out-dir", str(tmp_path / "grade"),
        "--json", os.path.join(EXAMPLES, "external_body_box_mm_zup.obj"),
    )
    assert proc.returncode == 1
    assert "aliases" in proc.stdout


def test_cli_grade_compare_json_cannot_alias_manifest_or_glb(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)
    manifest = tmp_path / "manifest.json"
    manifest_text = json.dumps(
        {
            "schema_version": "button-studio-grade-manifest/1",
            "unit": "mm",
            "up_axis": "z",
            "sizes": [{"size": "S", "body": "body.obj", "garment": "garment.obj"}],
        }
    )
    manifest.write_text(manifest_text)
    out_dir = tmp_path / "out"

    # --json pointing to the manifest itself must fail without modifying it.
    proc = _run(
        "grade-compare",
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--json", str(manifest),
    )
    assert proc.returncode == 1
    assert "aliases" in proc.stdout
    assert manifest.read_text() == manifest_text

    # --out-glb with --json pointing to size-S.glb must fail before writing.
    proc2 = _run(
        "grade-compare",
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--out-glb",
        "--json", str(out_dir / "size-S.glb"),
    )
    assert proc2.returncode == 1
    assert "aliases" in proc2.stdout
    assert not (out_dir / "size-S.glb").exists()


def test_compare_grades_rejects_cross_size_input_output_collision_before_writing(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    regions_m = out_dir / "size-S.report.json"
    regions_text = json.dumps({"schema_version": "button-studio-regions/1", "regions": {}})
    regions_m.write_text(regions_text)
    sizes = [
        GradeSize("S", str(body), str(garment), "mm", "z"),
        GradeSize("M", str(body), str(garment), "mm", "z", regions=str(regions_m)),
    ]
    with pytest.raises(ValidationError, match="aliases"):
        compare_grades(sizes, str(out_dir))
    assert regions_m.read_text() == regions_text


def test_load_grade_manifest_rejects_invalid_default_unit_and_non_utf8(tmp_path):
    body = tmp_path / "body.obj"
    garment = tmp_path / "garment.obj"
    _write_box_obj(body, 1000.0)
    _write_box_obj(garment, 1005.0)

    # Top-level invalid default unit (including NaN) must be rejected even when
    # every entry supplies its own unit.
    bad_default = tmp_path / "bad_default.json"
    bad_default.write_text(
        '{"schema_version":"button-studio-grade-manifest/1","unit":NaN,"up_axis":"z",'
        '"sizes":[{"size":"S","body":"body.obj","garment":"garment.obj","unit":"mm"}]}'
    )
    with pytest.raises(ValidationError, match="default unit"):
        load_grade_manifest(str(bad_default))

    # Non-UTF-8 manifest must raise ValidationError, not UnicodeDecodeError.
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(ValidationError, match="not valid UTF-8"):
        load_grade_manifest(str(bad_utf8))
