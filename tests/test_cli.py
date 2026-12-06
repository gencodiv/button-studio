import json
import os
import struct
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")


def _run(*args, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "button_studio", *args],
        cwd=cwd or REPO,
        env=env,
        capture_output=True,
        text=True,
    )


def test_cli_dress_and_inspect_passes(tmp_path):
    out = str(tmp_path / "out")
    proc = _run("dress-and-inspect", "--out", out)
    assert proc.returncode == 0, proc.stderr
    assert os.path.isfile(os.path.join(out, "report.json"))
    assert os.path.isfile(os.path.join(out, "dress.glb"))
    assert "verdict: PASS" in proc.stdout


def test_cli_penetration_fails_with_nonzero_exit(tmp_path):
    out = str(tmp_path / "fail")
    proc = _run("dress-and-inspect", "--ease-mm", "-5", "--out", out)
    assert proc.returncode != 0
    assert "verdict: FAIL" in proc.stdout
    assert "min_clearance" in proc.stdout


def test_cli_validate_body_accepts_valid(tmp_path):
    proc = _run("validate-body", os.path.join(REPO, "examples", "body_box.json"))
    assert proc.returncode == 0, proc.stdout
    assert "PASS" in proc.stdout


def test_cli_validate_body_rejects_open(tmp_path):
    proc = _run("validate-body", os.path.join(REPO, "examples", "body_box_open.json"))
    assert proc.returncode != 0
    assert "FAIL" in proc.stdout


def test_cli_inspect_meshes_known_clearance(tmp_path):
    report = tmp_path / "report.json"
    glb = tmp_path / "fit.glb"
    proc = _run(
        "inspect-meshes",
        "--body", os.path.join(REPO, "examples", "external_body_box_mm_zup.obj"),
        "--garment", os.path.join(REPO, "examples", "external_garment_box_10mm_mm_zup.obj"),
        "--unit", "mm",
        "--up-axis", "z",
        "--regions", os.path.join(REPO, "examples", "external_regions.json"),
        "--out-report", str(report),
        "--out-glb", str(glb),
    )
    assert proc.returncode == 0, proc.stdout
    assert "vertex clearance (mm): min=17.3205 median=17.3205" in proc.stdout
    assert "surface intersections: 0 triangle pair(s)" in proc.stdout
    data = json.loads(report.read_text())
    assert data["vertex_clearance"]["min_mm"] == pytest.approx(300.0 ** 0.5)
    assert data["regions"]["lower"]["vertex_count"] == 4
    assert data["surface_intersections"]["intersecting_triangle_pair_count"] == 0
    assert glb.stat().st_size > 0


def test_cli_inspect_meshes_rejects_open_body(tmp_path):
    source = os.path.join(REPO, "examples", "external_body_box_mm_zup.obj")
    lines = open(source).read().splitlines()
    open_body = tmp_path / "open.obj"
    open_body.write_text("\n".join(line for line in lines if not line.startswith("f 2 3 7")))
    proc = _run(
        "inspect-meshes",
        "--body", str(open_body),
        "--garment", os.path.join(REPO, "examples", "external_garment_box_10mm_mm_zup.obj"),
        "--unit", "mm",
        "--up-axis", "z",
        "--out-report", str(tmp_path / "report.json"),
    )
    assert proc.returncode == 1
    assert "FAIL:" in proc.stdout
    assert "non-manifold edge" in proc.stdout


def test_cli_inspect_meshes_rejects_unknown_unit():
    proc = _run(
        "inspect-meshes",
        "--body", "unused.obj",
        "--garment", "unused.obj",
        "--unit", "yards",
        "--up-axis", "z",
        "--out-report", "unused.json",
    )
    assert proc.returncode == 2
    assert "invalid choice" in proc.stderr


def test_cli_inspect_meshes_rejects_malformed_glb(tmp_path):
    encoded = b"[]  "
    data = (
        struct.pack("<III", 0x46546C67, 2, 32)
        + struct.pack("<II", len(encoded), 0x4E4F534A)
        + encoded
        + struct.pack("<II", 0, 0x004E4942)
    )
    path = tmp_path / "invalid.glb"
    path.write_bytes(data)
    proc = _run(
        "inspect-meshes",
        "--body", str(path),
        "--garment", os.path.join(REPO, "examples", "external_garment_box_10mm_mm_zup.obj"),
        "--unit", "m",
        "--up-axis", "y",
        "--out-report", str(tmp_path / "report.json"),
    )
    assert proc.returncode == 1
    assert "FAIL:" in proc.stdout
    assert "JSON root" in proc.stdout


def _write_single_mesh_glb(path, mesh, asset=None):
    import numpy as np

    positions = np.asarray(mesh.vertices, dtype="<f4").tobytes()
    indices = np.asarray(mesh.faces, dtype="<u4").tobytes()
    binary = positions + indices
    doc = {
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}
        ],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": mesh.n_vertices,
                "type": "VEC3",
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": mesh.faces.size,
                "type": "SCALAR",
            },
        ],
    }
    if asset is not None:
        doc["asset"] = asset
    encoded = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(encoded), 0x4E4F534A)
        + encoded
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


@pytest.mark.parametrize(
    "asset_override",
    [
        {"version": "1.0"},
        {"version": "3.0"},
        {"version": "2.1", "minVersion": "2.1"},
        {},
        None,
    ],
)
def test_cli_inspect_meshes_rejects_incompatible_gltf_asset_version(tmp_path, asset_override):
    from button_studio.analytic import make_box

    body_path = tmp_path / "body.glb"
    garment_path = tmp_path / "garment.glb"
    _write_single_mesh_glb(body_path, make_box((0.2, 0.2, 0.2)), asset=asset_override)
    _write_single_mesh_glb(
        garment_path, make_box((0.22, 0.22, 0.22)), asset={"version": "2.0"}
    )

    out_report = tmp_path / "report.json"
    proc = _run(
        "inspect-meshes",
        "--body", str(body_path),
        "--garment", str(garment_path),
        "--unit", "m",
        "--up-axis", "y",
        "--out-report", str(out_report),
    )
    assert proc.returncode == 1
    assert "FAIL:" in proc.stdout
    assert "asset" in proc.stdout
    assert not out_report.exists()


@pytest.mark.parametrize("index", [0.75, False, "0", -1, 2**64])
def test_cli_rejects_invalid_vertex_index(tmp_path, index):
    with open(os.path.join(REPO, "examples", "body_box.json")) as source:
        mesh = json.load(source)
    mesh["faces"][0][0] = index
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(mesh))
    proc = _run("validate-body", str(path))
    assert proc.returncode == 1
    assert "integer vertex indices" in proc.stdout


def test_inward_offset_exiting_opposite_surface_fails(tmp_path):
    proc = _run("dress-and-inspect", "--ease-mm", "-300", "--out", str(tmp_path))
    assert proc.returncode == 1
    assert "inward ease" in proc.stdout
    assert not (tmp_path / "report.json").exists()
