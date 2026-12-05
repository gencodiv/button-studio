import json
import os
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
