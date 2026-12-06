import json
import os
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
from button_studio.geometry import tri_tri_intersect
from button_studio.glb import read_glb, write_glb
from button_studio.inspect import InspectConfig, inspect
from button_studio.mesh import Mesh, ValidationError, ensure_outward, validate_body
from button_studio.sdf import SignedDistanceField


def _write_obj(path, mesh):
    lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in mesh.vertices]
    lines.extend(
        f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clean_glb_parts(mesh, split_primitives=False, parent_translation=None):
    positions = np.asarray(mesh.vertices, dtype="<f4").tobytes()
    binary = bytearray(positions)
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": []}],
        "buffers": [{"byteLength": 0}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)}
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": mesh.n_vertices,
                "type": "VEC3",
            }
        ],
    }
    face_parts = (
        [mesh.faces[: mesh.n_faces // 2], mesh.faces[mesh.n_faces // 2 :]]
        if split_primitives
        else [mesh.faces]
    )
    for faces in face_parts:
        indices = np.asarray(faces, dtype="<u4").tobytes()
        view_index = len(document["bufferViews"])
        accessor_index = len(document["accessors"])
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(indices)}
        )
        document["accessors"].append(
            {
                "bufferView": view_index,
                "componentType": 5125,
                "count": faces.size,
                "type": "SCALAR",
            }
        )
        document["meshes"][0]["primitives"].append(
            {
                "attributes": {"POSITION": 0},
                "indices": accessor_index,
                "mode": 4,
            }
        )
        binary.extend(indices)
    if parent_translation is not None:
        document["nodes"].append(
            {"children": [0], "translation": parent_translation}
        )
        document["scenes"][0]["nodes"] = [1]
    document["buffers"][0]["byteLength"] = len(binary)
    return document, binary


def _write_glb_document(path, document, binary):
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


def _write_clean_glb(path, mesh, split_primitives=False, parent_translation=None):
    document, binary = _clean_glb_parts(mesh, split_primitives, parent_translation)
    _write_glb_document(path, document, binary)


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


def test_shared_glb_position_accessor_preserves_topology(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    path = tmp_path / "shared.glb"
    _write_clean_glb(path, body, split_primitives=True)
    loaded_body, _ = load_external_mesh(str(path), "m", "y", "body")
    loaded_garment, _ = load_external_mesh(str(path), "m", "y", "garment")
    assert loaded_body.n_vertices == 8
    assert loaded_garment.n_vertices == 8
    np.testing.assert_array_equal(loaded_body.faces, body.faces)
    assert inspect(body, loaded_garment).garment_self_intersections == []


def test_glb_primitive_indices_cannot_address_another_primitive(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    document, binary = _clean_glb_parts(body, split_primitives=True)
    second_view = document["bufferViews"][2]
    struct.pack_into("<III", binary, second_view["byteOffset"], 8, 9, 10)
    path = tmp_path / "invalid-indices.glb"
    _write_glb_document(path, document, binary)
    with pytest.raises(ValidationError, match="exceeds its POSITION accessor"):
        load_external_mesh(str(path), "m", "y", "garment")


def test_glb_mesh_below_transformed_parent_is_rejected(tmp_path):
    path = tmp_path / "translated.glb"
    _write_clean_glb(
        path, make_box((1.0, 1.0, 1.0)), parent_translation=[10.0, 0.0, 0.0]
    )
    with pytest.raises(ValidationError, match="scene root"):
        load_external_mesh(str(path), "m", "y", "body")


@pytest.mark.parametrize("malformation", ["negative_accessor", "view_overflow", "buffer_uri"])
def test_malformed_glb_is_rejected(tmp_path, malformation):
    document, binary = _clean_glb_parts(make_box((1.0, 1.0, 1.0)))
    if malformation == "negative_accessor":
        document["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = -1
        match = "accessor reference"
    elif malformation == "view_overflow":
        document["bufferViews"][0]["byteLength"] = document["buffers"][0]["byteLength"] + 1
        match = "declared BIN buffer"
    else:
        document["buffers"][0]["uri"] = "external.bin"
        match = "external GLB buffers"
    path = tmp_path / f"{malformation}.glb"
    _write_glb_document(path, document, binary)
    with pytest.raises(ValidationError, match=match):
        load_external_mesh(str(path), "m", "y", "body")


def test_glb_json_root_must_be_an_object(tmp_path):
    path = tmp_path / "array.glb"
    _write_glb_document(path, [], b"")
    with pytest.raises(ValidationError, match="JSON root"):
        load_external_mesh(str(path), "m", "y", "body")


def test_output_paths_cannot_alias_inputs_or_each_other(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    body_path = tmp_path / "body.obj"
    garment_path = tmp_path / "garment.obj"
    _write_obj(body_path, body)
    _write_obj(garment_path, body)
    original = body_path.read_bytes()
    shared = tmp_path / "shared.out"
    with pytest.raises(ValidationError, match="aliases"):
        inspect_external_meshes(
            str(body_path), str(garment_path), "m", "y", str(shared), out_glb=str(shared)
        )
    with pytest.raises(ValidationError, match="aliases"):
        inspect_external_meshes(
            str(body_path), str(garment_path), "m", "y", str(body_path)
        )
    hard_link = tmp_path / "hard-link.out"
    os.link(body_path, hard_link)
    with pytest.raises(ValidationError, match="aliases"):
        inspect_external_meshes(
            str(body_path), str(garment_path), "m", "y", str(hard_link)
        )
    regions_path = tmp_path / "regions.json"
    regions_path.write_text(json.dumps({"regions": [{"name": "all", "vertex_indices": [0]}]}))
    with pytest.raises(ValidationError, match="aliases"):
        inspect_external_meshes(
            str(body_path),
            str(garment_path),
            "m",
            "y",
            str(regions_path),
            regions_path=str(regions_path),
        )
    region_hard_link = tmp_path / "regions-hard-link"
    region_symlink = tmp_path / "regions-symlink"
    os.link(regions_path, region_hard_link)
    os.symlink(regions_path, region_symlink)
    for alias in (region_hard_link, region_symlink):
        with pytest.raises(ValidationError, match="aliases"):
            inspect_external_meshes(
                str(body_path),
                str(garment_path),
                "m",
                "y",
                str(tmp_path / "report.json"),
                regions_path=str(regions_path),
                out_glb=str(alias),
            )
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "sub").mkdir(parents=True)
    os.symlink("../b/sub", tmp_path / "a" / "link")
    with pytest.raises(ValidationError, match="aliases"):
        inspect_external_meshes(
            str(body_path),
            str(garment_path),
            "m",
            "y",
            str(tmp_path / "b" / "out"),
            out_glb=str(tmp_path / "a" / "link" / ".." / "out"),
        )
    assert body_path.read_bytes() == original


def test_glb_export_rejects_float32_position_overflow(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    garment = Mesh(vertices=body.vertices + 1e40, faces=body.faces)
    path = tmp_path / "overflow.glb"
    with pytest.raises(ValidationError, match="float32"):
        write_glb(garment, np.zeros((8, 3)), body, str(path))
    assert not path.exists()


def test_glb_export_rejects_float32_quantization_degeneracy(tmp_path):
    translation = np.array([float(2**26), 0.0, 0.0])
    body = make_box((1.0, 1.0, 1.0))
    translated_body = Mesh(vertices=body.vertices + translation, faces=body.faces)
    garment = Mesh(vertices=body.vertices + translation + 0.01, faces=body.faces)
    path = tmp_path / "quantized.glb"
    with pytest.raises(ValidationError, match="quantization.*degenerate"):
        write_glb(garment, np.zeros((8, 3)), translated_body, str(path))
    assert not path.exists()


def test_region_bounds_reject_booleans_and_numeric_strings(tmp_path):
    garment = Mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    path = tmp_path / "regions.json"
    path.write_text(
        json.dumps({"regions": [{"name": "bad", "y_band_m": [False, "1"]}]})
    )
    with pytest.raises(ValidationError, match="JSON numbers"):
        load_region_definitions(str(path), garment)


def test_shallow_angle_coplanar_crossing_is_not_discarded():
    body = make_box((1.0, 1.0, 1.0))
    garment = Mesh(
        vertices=np.array(
            [
                [-1.0, 0.0, 1.1],
                [1.0, 0.0, 1.1],
                [0.0, 1.0, 1.1],
                [-1.0, -1e-14, 1.1],
                [1.0, 1e-14, 1.1],
                [0.0, -1.0, 1.1],
            ]
        ),
        faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    np.testing.assert_allclose(result.clearance_mm, [100.0] * 6, atol=1e-12)
    assert result.body_garment_intersections == []
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_literal_z_up_rotation_and_asymmetric_obj_loading(tmp_path):
    normalized, _ = normalize_coordinates(np.array([[1.0, 2.0, 3.0]]), "m", "z")
    np.testing.assert_array_equal(normalized, [[1.0, 3.0, -2.0]])
    garment = Mesh(
        vertices=np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    path = tmp_path / "asymmetric.obj"
    _write_obj(path, garment)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    loaded, _ = load_external_mesh(str(path), "m", "z", "garment")
    np.testing.assert_array_equal(loaded.vertices[0], [1.0, 3.0, -2.0])


def test_unreferenced_body_and_garment_vertices_are_rejected(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    stray_body = Mesh(
        vertices=np.vstack([body.vertices, [20.0, 20.0, 20.0]]), faces=body.faces
    )
    path = tmp_path / "stray-body.obj"
    _write_obj(path, stray_body)
    with pytest.raises(ValidationError, match="unreferenced vertex"):
        load_external_mesh(str(path), "m", "y", "body")

    stray_garment = Mesh(
        vertices=np.array(
            [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    path = tmp_path / "stray-garment.obj"
    _write_obj(path, stray_garment)
    with pytest.raises(ValidationError, match="unreferenced vertex"):
        load_external_mesh(str(path), "m", "y", "garment")


@pytest.mark.parametrize(
    "deformation", ["skin", "node_weights", "node_extensions", "mesh_weights", "targets"]
)
def test_glb_deformation_and_node_extensions_are_rejected(tmp_path, deformation):
    document, binary = _clean_glb_parts(make_box((1.0, 1.0, 1.0)))
    if deformation == "skin":
        document["nodes"][0]["skin"] = 0
    elif deformation == "node_weights":
        document["nodes"][0]["weights"] = [1.0]
    elif deformation == "node_extensions":
        document["nodes"][0]["extensions"] = {"unsupported": {}}
    elif deformation == "mesh_weights":
        document["meshes"][0]["weights"] = [1.0]
    else:
        document["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 1}]
    path = tmp_path / f"{deformation}.glb"
    _write_glb_document(path, document, binary)
    with pytest.raises(ValidationError, match="not supported"):
        load_external_mesh(str(path), "m", "y", "body")


def test_region_y_band_and_bounds_select_expected_vertices(tmp_path):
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
    path = tmp_path / "regions.json"
    path.write_text(
        json.dumps(
            {
                "regions": [
                    {"name": "lower", "y_band_m": [0.0, 0.0]},
                    {
                        "name": "upper",
                        "bounds_m": [[1.0, 1.0, 0.0], [2.0, 1.0, 1.0]],
                    },
                ]
            }
        )
    )
    lower, upper = load_region_definitions(str(path), garment)
    np.testing.assert_array_equal(lower.vertex_indices, [0, 2])
    np.testing.assert_array_equal(upper.vertex_indices, [1, 3])
    assert upper.selector["bounds_m"] == [[1.0, 1.0, 0.0], [2.0, 1.0, 1.0]]


@pytest.mark.parametrize("reference_case", ["boolean_scene_root", "invalid_other_mesh"])
def test_glb_scene_and_mesh_references_are_validated(tmp_path, reference_case):
    document, binary = _clean_glb_parts(make_box((1.0, 1.0, 1.0)))
    if reference_case == "boolean_scene_root":
        document["scenes"][0]["nodes"] = [False]
    else:
        document["nodes"].append({"mesh": 29})
        document["scenes"][0]["nodes"] = [0, 1]
    path = tmp_path / f"{reference_case}.glb"
    _write_glb_document(path, document, binary)
    with pytest.raises(ValidationError, match="reference"):
        load_external_mesh(str(path), "m", "y", "body")


def test_glb_export_rejects_cancelled_vertex_normals(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    garment = Mesh(
        vertices=np.array(
            [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 1.0, 2.0]]
        ),
        faces=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
    )
    path = tmp_path / "zero-normals.glb"
    with pytest.raises(ValidationError, match="non-zero finite normal"):
        write_glb(garment, np.zeros((4, 3)), body, str(path))
    assert not path.exists()


def test_translated_inward_body_is_rejected():
    body = make_box(
        (0.125, 0.125, 0.125), center=(56937.8, 46554.3, 74337.4)
    )
    inward = Mesh(vertices=body.vertices, faces=body.faces[:, ::-1])
    with pytest.raises(ValidationError, match="signed volume.*<= 0"):
        validate_body(inward)


def test_coplanar_face_overlap_survives_plane_distance_cancellation():
    base = np.array(
        [
            [754116.0, 80330.0, 345202.0],
            [-876322.0, 140148.0, 1915822.0],
            [1007926.0, -420610.0, 592332.0],
        ]
    ) / float(2**20)
    body = ensure_outward(
        Mesh(
            vertices=np.vstack([base, [0.25, 0.0, 0.25]]),
            faces=np.array(
                [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64
            ),
        )
    )
    validate_body(body)
    garment = Mesh(
        vertices=(base + base.sum(axis=0)) / 4.0,
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.body_garment_intersections
    assert not result.passed


def test_disjoint_nearly_collinear_coplanar_triangles_do_not_intersect():
    first = np.array(
        [
            [-0.5797327665346951, 0.21791829358679787, 0.0],
            [-0.7113810955809985, 0.3206251123596822, 0.0],
            [-0.9657483401703938, -0.1411456820482973, 0.0],
        ]
    )
    second = np.array(
        [
            [-1.912508577570159, 1.257697261390924, 0.0],
            [-2.965847693134452, 2.0794707729301494, 0.0],
            [-2.7593695444648523, 1.2581666321389993, 0.0],
        ]
    )
    assert not tri_tri_intersect(*first, *second)


def test_mm_region_boundary_matches_metre_representation(tmp_path):
    points, _ = normalize_coordinates(
        np.array([[0.0, 9.0, 0.0], [0.0, 10.0, 0.0], [0.0, 11.0, 0.0]]),
        "mm",
        "y",
    )
    assert points[0, 1] == 0.009
    garment = Mesh(vertices=points, faces=np.array([[0, 1, 2]], dtype=np.int64))
    path = tmp_path / "regions.json"
    path.write_text(json.dumps({"regions": [{"name": "inclusive", "y_band_m": [0.0, 0.009]}]}))
    definition = load_region_definitions(str(path), garment)[0]
    np.testing.assert_array_equal(definition.vertex_indices, [0])


def test_extreme_external_geometry_raises_typed_validation_error(tmp_path):
    body_path = tmp_path / "body.obj"
    garment_path = tmp_path / "garment.obj"
    _write_obj(body_path, make_box((1.0, 1.0, 1.0)))
    garment = Mesh(
        vertices=np.array(
            [[1e160, 0.0, 0.0], [0.0, 1e160, 0.0], [0.0, 0.0, 1e160]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    _write_obj(garment_path, garment)
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(
        ValidationError, match="float64 intersection"
    ):
        inspect_external_meshes(
            str(body_path), str(garment_path), "m", "y", str(tmp_path / "report.json")
        )


def test_exact_interval_fallback_catches_edge_crossing_inside_base():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 1.0]]
            ),
            faces=np.array(
                [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64
            ),
        )
    )
    validate_body(body)
    x = 3.0531133177191805e-16
    garment = Mesh(
        vertices=np.array(
            [[x, 1.0, -0.0625], [x, 0.9999999999999991, 0.109375], [x, 1.05, 0.109375]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.body_garment_intersections
    assert not result.passed


def test_unreliable_mixed_plane_signs_do_not_create_false_intersection():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [
                    [12.0, -74.0, -17.0],
                    [30.0, -55.0, 10.0],
                    [40.0, -42.0, 29.0],
                    [25.0, -40.0, -3.0],
                ]
            )
            / 1000.0,
            faces=np.array(
                [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64
            ),
        )
    )
    validate_body(body)
    garment = Mesh(
        vertices=np.array(
            [[-12.0, -37.0, 49.0], [4.0, -58.0, 11.0], [16.0, -16.0, 77.0]]
        )
        / 1000.0,
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.body_garment_intersections == []
    assert result.passed


def test_noncoplanar_edge_to_edge_contact_is_detected():
    first = np.array(
        [[0.0, 0.0, -1.0], [-2.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
    )
    second = np.array(
        [[0.0, 1.0, 0.0], [0.0, 2.0, -1.0], [-1.0, 0.0, -1.0]]
    )
    assert tri_tri_intersect(*first, *second)


def test_sliver_normal_uncertainty_does_not_miss_crossing():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [
                    [0.5632005389288899, 0.09740881967670033, -0.9914480088355841],
                    [0.5646716095069111, 0.0971052217105389, -0.991963333820349],
                    [1.4547887467327076, 0.3648426573146649, -1.8843053621105637],
                    [0.6841123489500801, -0.1827597755528492, -1.5763507751055665],
                ]
            ),
            faces=np.array(
                [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [
                [-0.09849226654816867, -0.56720082270058, -0.4463092824256356],
                [0.567702303382875, 0.10100929650322721, -0.9947970650288729],
                [0.3795609282626146, -0.08770129387700284, -0.839897505273068],
            ]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert {pair[0] for pair in result.body_garment_intersections} == {0, 1}


def test_sliver_normal_uncertainty_does_not_create_crossing():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [
                    [-0.9884130453760204, 0.40376563356503664, -0.29192741135058115],
                    [-0.9878252760210586, 0.4032704028213079, -0.2938046335608228],
                    [-1.9414281107509677, -0.3009051665523285, 0.5781650261257342],
                    [-0.9317586430677351, -0.1038482752890133, 0.1865238086681691],
                ]
            ),
            faces=np.array(
                [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [
                [-0.42904925773025515, -0.03869727412259105, 0.26163936157987555],
                [-1.2595601120150144, 0.6182231032872416, -0.5621402190156484],
                [-0.7284838199798138, 0.19815052218796111, -0.03536828961226896],
            ]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.body_garment_intersections == []


def test_thin_garment_edge_crossing_is_not_filtered_out():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [[0.0, 0.0, 0.0], [0.1, 0.3, 1.0], [-1.0, -3.0, 1.0], [-1.0, 1.0, 0.5]]
            ),
            faces=np.array(
                [[0, 1, 2], [0, 2, 3], [2, 1, 3], [1, 0, 3]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [[3.65e-17, 1e-16, 0.25], [3.44e-17, 1e-16, 0.25], [4.11e-17, 1e-16, 0.8]]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.body_garment_intersections == [(0, 0)]


def test_output_directory_creation_follows_symlink_before_dot_dot(tmp_path):
    body = make_box((1.0, 1.0, 1.0))
    garment = make_box((1.01, 1.01, 1.01))
    body_path = tmp_path / "body.obj"
    garment_path = tmp_path / "garment.obj"
    _write_obj(body_path, body)
    _write_obj(garment_path, garment)
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "sub").mkdir(parents=True)
    os.symlink("../b/sub", tmp_path / "a" / "link")
    report_path = tmp_path / "a" / "link" / ".." / "new" / "report.json"
    inspect_external_meshes(
        str(body_path), str(garment_path), "m", "y", str(report_path)
    )
    assert (tmp_path / "b" / "new" / "report.json").is_file()
    assert not (tmp_path / "a" / "new").exists()


def test_origin_edge_contact_uses_exact_interval_predicate():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [
                    [-0.125, -0.15, 0.0],
                    [0.125, 0.15, 0.0],
                    [0.175, -0.15, 0.225],
                    [0.17833712675, -0.107970468, 0.20123455875],
                ]
            ),
            faces=np.array(
                [[0, 1, 2], [0, 2, 3], [2, 1, 3], [1, 0, 3]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [
                [-0.0524985, -0.13499775, 0.04499875],
                [0.0524985, 0.13499775, -0.04499875],
                [-0.1775, 0.07499825, -0.1799995],
            ]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert set(result.body_garment_intersections) == {(0, 0), (3, 0)}
    assert not result.passed


def test_coplanar_projection_axis_uses_exact_normal():
    h = 2.0**-60
    x = np.array([0.5 - 2.0**-51, -1.0, 1.0])
    first = np.column_stack((x, 3 * x, [0.0, 0.0, h]))
    second = np.column_stack((x, 3 * x, [-2 * h, -2 * h, h / 2]))
    separator = h * (20 * x - 11) / 16
    assert np.all(first[:, 2] > separator) and np.all(second[:, 2] < separator)
    garment = Mesh(
        vertices=np.vstack((first, second)),
        faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
    )
    result = inspect(make_box((1.1, 3.1, 0.125), (0.0, 0.0, -0.25)), garment)
    assert result.garment_self_intersections == []
    assert result.passed


def test_translated_adjacent_coplanar_overlap_is_not_lost():
    translation = 1_000_000.0
    scale = 2.0**-10
    body = make_box(
        (0.5, 0.5, 0.125), (translation, translation, -0.25)
    )
    garment = Mesh(
        vertices=np.array(
            [
                [translation, translation, 0.0],
                [translation + 2 * scale, translation, 0.0],
                [translation, translation + 2 * scale, 0.0],
                [translation + scale, translation, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_exact_adjacent_clipping_preserves_distinct_projected_vertices():
    garment = Mesh(
        vertices=np.array(
            [
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.125, 0.12500000000000011, 0.0],
                [0.0, 1.3877787807814457e-17, 0.0],
                [0.125, 0.125, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [1, 3, 4]], dtype=np.int64),
    )
    body = make_box((1.1, 1.1, 0.125), (1.0, 1.0, -0.25))
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_exact_adjacent_coplanarity_does_not_depend_on_float_normals():
    x = 0.5 - 2.0**-51
    garment = Mesh(
        vertices=np.array(
            [[x, 3 * x, 0.0], [-1.0, -3.0, 0.0], [1.0, 3.0, 2.0**-60], [0.0, 0.0, 2.0**-63]]
        ),
        faces=np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64),
    )
    body = make_box((1.1, 3.1, 0.125), (0.0, 0.0, -0.25))
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_noncoplanar_shared_edge_is_proper_despite_float_normals():
    garment = Mesh(
        vertices=np.array(
            [
                [-1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 2.0**-60],
                [0.0, 2.0**-55, 2.0**-60],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 3, 1]], dtype=np.int64),
    )
    body = make_box((2.0, 2.0, 0.5), (0.0, 0.0, -1.5))
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    assert result.garment_self_intersections == []


def test_sliver_body_vertex_clearance_snaps_to_contact():
    body = ensure_outward(
        Mesh(
            vertices=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1e-8, 0.0], [1.0, 0.0, 1.0]]
            ),
            faces=np.array(
                [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [
                [0.75, 5e-9, -5e-10],
                [0.77, 5e-9, -5e-10],
                [0.76, 5.2e-9, -5e-10],
            ]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    np.testing.assert_array_equal(result.clearance_mm, [0.0, 0.0, 0.0])


def test_bvh_recomputes_final_sliver_closest_point_exactly():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.3, 0.0])
    c = np.array([0.75, 0.225003, 0.0])
    body = ensure_outward(
        Mesh(
            vertices=np.array([a, b, c, [0.0, 0.0, 1.0]]),
            faces=np.array(
                [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64
            ),
        )
    )
    garment = Mesh(
        vertices=np.array(
            [
                (3 * b + 7 * c) / 32.0 + [0.0, 0.0, 5e-10],
                (4 * b + 7 * c) / 32.0 + [0.0, 0.0, 5e-10],
                (3 * b + 8 * c) / 32.0 + [0.0, 0.0, 5e-10],
            ]
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    result = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    np.testing.assert_array_equal(result.clearance_mm, [0.0, 0.0, 0.0])


def test_coplanar_segment_overlap_beyond_shared_vertex_is_improper():
    garment = Mesh(
        vertices=np.array(
            [
                [0.0, -1.1, 0.0],
                [0.4, -1.1, 0.0],
                [0.0, -1.1, 0.4],
                [0.2, -1.1, 0.0],
                [0.0, -1.1, -0.4],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
    )
    result = inspect(
        make_box((1.0, 1.0, 1.0)), garment, InspectConfig(face_sample_scheme="none")
    )
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_noncoplanar_segment_overlap_beyond_shared_vertex_is_improper():
    garment = Mesh(
        vertices=np.array(
            [
                [0, 0, 0],
                [-101881342, 118576984, -369724671],
                [-408622242, 352963590, 74228465],
                [-510503584, 471540574, -295496206],
                [-119517206, -147700099, -19539570],
            ],
            dtype=np.float64,
        )
        / float(2**31)
        + [0.0, 0.0, 1.25],
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
    )
    result = inspect(
        make_box((1.0, 1.0, 1.0)), garment, InspectConfig(face_sample_scheme="none")
    )
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed


def test_near_coplanar_segment_overlap_beyond_shared_vertex_is_improper():
    garment = Mesh(
        vertices=np.array(
            [
                [0.0, -1.125, 0.0],
                [0.5, -1.125, 0.0],
                [0.0, -1.125, 0.5],
                [0.25, -1.125, 0.0],
                [0.0, -1.125 + 2.0**-44, -0.5],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
    )
    result = inspect(
        make_box((1.0, 1.0, 1.0)), garment, InspectConfig(face_sample_scheme="none")
    )
    assert result.garment_self_intersections == [(0, 1)]
    assert not result.passed
