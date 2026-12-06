import json
import struct

import numpy as np
import pytest

from button_studio.analytic import make_box
from button_studio.external import inspect_external_meshes
from button_studio.external_io import (
    UP_AXIS_ROTATION,
    load_external_mesh,
    load_region_definitions,
    normalize_coordinates,
)
from button_studio.glb import read_glb
from button_studio.inspect import InspectConfig, inspect
from button_studio.mesh import Mesh, ValidationError
from button_studio.sdf import SignedDistanceField


def _write_obj(path, mesh):
    lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in mesh.vertices]
    lines.extend(
        f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_clean_glb(path, mesh):
    positions = np.asarray(mesh.vertices, dtype="<f4").tobytes()
    indices = np.asarray(mesh.faces, dtype="<u4").tobytes()
    binary = positions + indices + b"\x00" * ((-len(indices)) % 4)
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}
                ]
            }
        ],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {
                "buffer": 0,
                "byteOffset": len(positions),
                "byteLength": len(indices),
            },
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
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(encoded), 0x4E4F534A)
        + encoded
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def test_mm_z_up_and_m_y_up_have_identical_signed_distances():
    body = make_box((1.0, 1.0, 1.0))
    points = np.array(
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
    )
    rotation = UP_AXIS_ROTATION["z"]
    body_mm_z, metadata = normalize_coordinates(
        body.vertices @ rotation * 1000.0, "mm", "z"
    )
    points_mm_z, _ = normalize_coordinates(points @ rotation * 1000.0, "mm", "z")

    np.testing.assert_allclose(body_mm_z, body.vertices, atol=1e-15)
    np.testing.assert_allclose(points_mm_z, points, atol=1e-15)
    assert metadata["rotation_determinant"] == 1.0
    assert metadata["winding_preserved"] is True

    canonical_sdf = SignedDistanceField(body)
    converted_body = Mesh(vertices=body_mm_z, faces=body.faces)
    converted_sdf = SignedDistanceField(converted_body)
    np.testing.assert_array_equal(
        converted_sdf.signed_distances(points_mm_z),
        canonical_sdf.signed_distances(points),
    )


def test_obj_and_clean_glb_loading_normalize_to_the_same_mesh(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    raw = Mesh(vertices=body.vertices @ UP_AXIS_ROTATION["z"] * 1000.0, faces=body.faces)
    obj_path = tmp_path / "body.obj"
    glb_path = tmp_path / "body.glb"
    _write_obj(obj_path, raw)
    _write_clean_glb(glb_path, raw)

    obj_mesh, _ = load_external_mesh(str(obj_path), "mm", "z", "body")
    glb_mesh, _ = load_external_mesh(str(glb_path), "mm", "z", "body")
    np.testing.assert_allclose(obj_mesh.vertices, body.vertices, atol=1e-15)
    np.testing.assert_allclose(glb_mesh.vertices, body.vertices, atol=1e-15)
    np.testing.assert_array_equal(obj_mesh.faces, body.faces)
    np.testing.assert_array_equal(glb_mesh.faces, body.faces)


def test_triangle_pierces_box_while_every_vertex_has_one_mm_clearance(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    garment = Mesh(
        vertices=np.array(
            [[-1.001, 0.0, 0.0], [1.001, -1.0, 0.0], [0.0, 1.001, 0.0]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    np.testing.assert_allclose(result.clearance_mm, [1.0, 1.0, 1.0], atol=1e-12)
    assert result.body_garment_intersections

    body_path = tmp_path / "body.obj"
    garment_path = tmp_path / "garment.obj"
    regions_path = tmp_path / "regions.json"
    _write_obj(body_path, body)
    _write_obj(garment_path, garment)
    regions_path.write_text(
        json.dumps({"regions": [{"name": "piercing", "vertex_indices": [0, 1, 2]}]})
    )
    out = inspect_external_meshes(
        str(body_path),
        str(garment_path),
        "m",
        "y",
        str(tmp_path / "report.json"),
        regions_path=str(regions_path),
    )
    assert out.report["vertex_clearance"]["min_mm"] == pytest.approx(1.0)
    assert out.report["vertex_clearance"]["penetration_vertex_count"] == 0
    assert out.report["surface_intersections"]["intersecting_triangle_pair_count"] > 0
    assert out.report["regions"]["piercing"]["surface_intersection_count"] == 1


def test_region_metrics_match_hand_calculation_and_glb_extras(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    garment = Mesh(
        vertices=np.array(
            [
                [1.025, 0.0, 0.0],
                [1.030, 1.0, 0.0],
                [1.035, 0.0, 1.0],
                [1.040, 1.0, 1.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
    )
    body_path = tmp_path / "body.obj"
    garment_path = tmp_path / "garment.obj"
    regions_path = tmp_path / "regions.json"
    _write_obj(body_path, body)
    _write_obj(garment_path, garment)
    regions_path.write_text(
        json.dumps({"regions": [{"name": "first_two", "vertex_indices": [0, 1]}]})
    )
    glb_path = tmp_path / "fit.glb"
    out = inspect_external_meshes(
        str(body_path),
        str(garment_path),
        "m",
        "y",
        str(tmp_path / "report.json"),
        regions_path=str(regions_path),
        out_glb=str(glb_path),
    )

    region = out.report["regions"]["first_two"]
    assert region["vertex_count"] == 2
    assert region["min_mm"] == pytest.approx(25.0)
    assert region["median_mm"] == pytest.approx(27.5)
    assert region["p05_mm"] == pytest.approx(25.25)
    assert region["p95_mm"] == pytest.approx(29.75)
    assert region["penetration_vertex_count"] == 0
    assert region["surface_intersection_count"] == 0

    exported = read_glb(str(glb_path))["garment"]["extras"]["button_studio"]
    assert np.all(np.asarray(exported["vertex_clearance_mm"]) > 20.0)
    np.testing.assert_allclose(
        exported["vertex_clearance_mm"], [25.0, 30.0, 35.0, 40.0], atol=1e-9
    )
    assert exported["regions"]["first_two"]["median_mm"] == pytest.approx(27.5)


def test_open_body_is_rejected(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    open_body = Mesh(vertices=body.vertices, faces=body.faces[:-1])
    path = tmp_path / "open.obj"
    _write_obj(path, open_body)
    with pytest.raises(ValidationError, match="non-manifold edge"):
        load_external_mesh(str(path), "m", "y", "body")


def test_nonfinite_and_degenerate_meshes_are_rejected(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    body.vertices[0, 0] = np.nan
    path = tmp_path / "nonfinite.obj"
    _write_obj(path, body)
    with pytest.raises(ValidationError, match="non-finite"):
        load_external_mesh(str(path), "m", "y", "body")

    garment = Mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    path = tmp_path / "degenerate.obj"
    _write_obj(path, garment)
    with pytest.raises(ValidationError, match="degenerate"):
        load_external_mesh(str(path), "m", "y", "garment")


def test_unknown_unit_is_a_typed_validation_error():
    with pytest.raises(ValidationError, match="unknown unit"):
        normalize_coordinates(np.zeros((1, 3)), "yards", "y")


def test_out_of_range_region_vertex_index_is_rejected(tmp_path):
    garment = Mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    path = tmp_path / "regions.json"
    path.write_text(json.dumps({"regions": [{"name": "bad", "vertex_indices": [3]}]}))
    with pytest.raises(ValidationError, match=r"\[0, 2\]"):
        load_region_definitions(str(path), garment)
