"""External mesh loading, coordinate normalization, and region selection.

The boundary accepts OBJ and a deliberately narrow clean-GLB contract. All
geometry is normalized once to float64 metres, y up, +z front. The z-up to
y-up rotation has determinant +1, so face winding and SDF signs are preserved.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .glb import CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, GLTF_VERSION
from .mesh import Mesh, ValidationError, validate_body, validate_garment

UNIT_SCALE_M = {"m": 1.0, "cm": 0.01, "mm": 0.001}
UP_AXIS_ROTATION = {
    "y": np.eye(3, dtype=np.float64),
    "z": np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    ),
}


@dataclass(frozen=True)
class RegionDefinition:
    name: str
    selector: Dict[str, object]
    vertex_indices: np.ndarray


def normalize_coordinates(
    vertices: np.ndarray, unit: str, up_axis: str
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Return canonical metre/y-up coordinates and their transform metadata."""
    if unit not in UNIT_SCALE_M:
        raise ValidationError(
            f"unknown unit {unit!r}; expected one of {sorted(UNIT_SCALE_M)}"
        )
    if up_axis not in UP_AXIS_ROTATION:
        raise ValidationError(
            f"unknown up axis {up_axis!r}; expected one of {sorted(UP_AXIS_ROTATION)}"
        )
    raw = np.asarray(vertices, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValidationError("external mesh: vertices must be an (N, 3) array")
    if not np.all(np.isfinite(raw)):
        bad = int(np.sum(~np.isfinite(raw)))
        raise ValidationError(
            f"external mesh: {bad} non-finite vertex coordinate(s)"
        )

    rotation = UP_AXIS_ROTATION[up_axis]
    determinant = float(np.linalg.det(rotation))
    if determinant != 1.0:
        raise ValidationError("coordinate rotation must have determinant exactly +1")
    scale = UNIT_SCALE_M[unit]
    normalized = np.ascontiguousarray((raw @ rotation.T) * scale, dtype=np.float64)
    if not np.all(np.isfinite(normalized)):
        raise ValidationError("external mesh: coordinate normalization overflowed")
    metadata: Dict[str, object] = {
        "input_unit": unit,
        "input_up_axis": up_axis,
        "scale_m_per_input_unit": scale,
        "rotation_matrix": rotation.tolist(),
        "rotation_determinant": determinant,
        "winding_preserved": True,
        "canonical_frame": "metres, y up, +z front",
    }
    return normalized, metadata


def load_external_mesh(
    path: str, unit: str, up_axis: str, kind: str
) -> Tuple[Mesh, Dict[str, object]]:
    """Load and validate one external body or garment mesh."""
    if kind not in ("body", "garment"):
        raise ValidationError("mesh kind must be 'body' or 'garment'")
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".obj":
        vertices, faces = _read_obj(path)
    elif suffix == ".glb":
        vertices, faces = _read_clean_glb(path)
    else:
        raise ValidationError(
            f"{path}: unsupported mesh format {suffix!r}; expected .obj or .glb"
        )
    vertices, normalization = normalize_coordinates(vertices, unit, up_axis)
    mesh = Mesh(
        vertices=vertices,
        faces=faces,
        name=os.path.splitext(os.path.basename(path))[0],
    )
    if kind == "body":
        validate_body(mesh)
    else:
        validate_garment(mesh)
    return mesh, normalization


def _read_obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    vertices: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            try:
                if fields[0] == "v":
                    if len(fields) != 4:
                        raise ValidationError("vertex must have exactly three coordinates")
                    vertices.append([float(value) for value in fields[1:]])
                elif fields[0] == "f":
                    if len(fields) < 4:
                        raise ValidationError("face must have at least three vertices")
                    polygon = [
                        _obj_vertex_index(token, len(vertices)) for token in fields[1:]
                    ]
                    for index in range(1, len(polygon) - 1):
                        faces.append([polygon[0], polygon[index], polygon[index + 1]])
            except (ValueError, IndexError) as exc:
                if isinstance(exc, ValidationError):
                    detail = str(exc)
                else:
                    detail = "invalid numeric value"
                raise ValidationError(
                    f"{path}:{line_number}: {detail}"
                ) from exc
    if not vertices or not faces:
        raise ValidationError(f"{path}: OBJ must contain vertices and faces")
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
    )


def _obj_vertex_index(token: str, vertex_count: int) -> int:
    position = token.split("/")[0]
    if not position:
        raise ValidationError("face vertex has no position index")
    index = int(position)
    if index == 0:
        raise ValidationError("OBJ indices are 1-based; zero is invalid")
    resolved = index - 1 if index > 0 else vertex_count + index
    if resolved < 0 or resolved >= vertex_count:
        raise ValidationError(f"OBJ vertex index {index} is out of range")
    return resolved


def _read_clean_glb(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 20:
        raise ValidationError(f"{path}: truncated GLB")
    magic, version, declared_length = struct.unpack("<III", data[:12])
    if magic != GLTF_MAGIC or version != GLTF_VERSION:
        raise ValidationError(f"{path}: not a glTF 2.0 GLB")
    if declared_length != len(data):
        raise ValidationError(f"{path}: GLB length does not match its header")

    offset = 12
    json_data: Optional[bytes] = None
    bin_data: Optional[bytes] = None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValidationError(f"{path}: truncated GLB chunk header")
        length, chunk_type = struct.unpack("<II", data[offset : offset + 8])
        start = offset + 8
        end = start + length
        if end > len(data):
            raise ValidationError(f"{path}: truncated GLB chunk")
        if chunk_type == CHUNK_JSON and json_data is None:
            json_data = data[start:end]
        elif chunk_type == CHUNK_BIN and bin_data is None:
            bin_data = data[start:end]
        offset = end
    if json_data is None or bin_data is None:
        raise ValidationError(f"{path}: clean GLB requires JSON and BIN chunks")

    try:
        gltf = json.loads(json_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{path}: invalid GLB JSON") from exc
    if gltf.get("extensionsRequired"):
        raise ValidationError(f"{path}: required GLB extensions are not supported")
    meshes = gltf.get("meshes")
    if not isinstance(meshes, list) or len(meshes) != 1:
        raise ValidationError(f"{path}: clean GLB must contain exactly one mesh")
    nodes = [
        node for node in gltf.get("nodes", []) if node.get("mesh") == 0
    ]
    if len(nodes) != 1:
        raise ValidationError(f"{path}: clean GLB mesh must be referenced by one node")
    if any(key in nodes[0] for key in ("matrix", "translation", "rotation", "scale")):
        raise ValidationError(f"{path}: clean GLB node transforms are not supported")

    all_positions: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    vertex_offset = 0
    primitives = meshes[0].get("primitives", [])
    if not primitives:
        raise ValidationError(f"{path}: clean GLB mesh has no primitives")
    for primitive in primitives:
        if primitive.get("mode", 4) != 4 or "indices" not in primitive:
            raise ValidationError(
                f"{path}: clean GLB requires indexed triangle primitives"
            )
        if primitive.get("extensions"):
            raise ValidationError(f"{path}: GLB primitive extensions are not supported")
        attributes = primitive.get("attributes", {})
        if "POSITION" not in attributes:
            raise ValidationError(f"{path}: GLB primitive has no POSITION accessor")
        positions = _read_glb_accessor(
            gltf, bin_data, attributes["POSITION"], "VEC3", 5126
        )
        indices = _read_glb_accessor(
            gltf, bin_data, primitive["indices"], "SCALAR", None
        ).reshape(-1)
        if indices.size % 3:
            raise ValidationError(f"{path}: GLB triangle index count is not divisible by 3")
        all_positions.append(positions.astype(np.float64))
        all_faces.append(indices.reshape(-1, 3).astype(np.int64) + vertex_offset)
        vertex_offset += positions.shape[0]
    return np.concatenate(all_positions), np.concatenate(all_faces)


def _read_glb_accessor(
    gltf: Dict[str, object],
    bin_data: bytes,
    accessor_index: int,
    expected_type: str,
    expected_component: Optional[int],
) -> np.ndarray:
    try:
        accessor = gltf["accessors"][accessor_index]
        if accessor.get("sparse"):
            raise ValidationError("sparse GLB accessors are not supported")
        if accessor["type"] != expected_type:
            raise ValidationError(f"expected GLB accessor type {expected_type}")
        component_type = accessor["componentType"]
        if expected_component is not None and component_type != expected_component:
            raise ValidationError("GLB POSITION accessors must contain float32 values")
        dtypes = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
        if component_type not in dtypes or (
            expected_component is None and component_type == 5126
        ):
            raise ValidationError("unsupported GLB accessor component type")
        view = gltf["bufferViews"][accessor["bufferView"]]
        if view.get("buffer", 0) != 0:
            raise ValidationError("clean GLB supports only buffer zero")
        count = int(accessor["count"])
        components = 3 if expected_type == "VEC3" else 1
        dtype = np.dtype(dtypes[component_type])
        tight_stride = components * dtype.itemsize
        stride = int(view.get("byteStride", tight_stride))
        if count <= 0 or stride < tight_stride:
            raise ValidationError("invalid GLB accessor layout")
        start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        length = (count - 1) * stride + tight_stride
        view_end = int(view.get("byteOffset", 0)) + int(view["byteLength"])
        if start < 0 or start + length > view_end or start + length > len(bin_data):
            raise ValidationError("GLB accessor exceeds its buffer view")
        array = np.ndarray(
            shape=(count, components),
            dtype=dtype,
            buffer=bin_data,
            offset=start,
            strides=(stride, dtype.itemsize),
        ).copy()
        return array
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f"invalid GLB accessor {accessor_index}: {exc}") from exc


def load_region_definitions(path: str, garment: Mesh) -> List[RegionDefinition]:
    """Load deterministic vertex selectors expressed in canonical metres."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("regions") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValidationError("region file must contain a non-empty 'regions' list")
    definitions: List[RegionDefinition] = []
    names = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValidationError(f"region {index} must be an object")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValidationError(f"region {index} needs a non-empty name")
        if name in names:
            raise ValidationError(f"duplicate region name {name!r}")
        names.add(name)
        selectors = [
            key for key in ("vertex_indices", "y_band_m", "bounds_m") if key in entry
        ]
        if len(selectors) != 1 or len(entry) != 2:
            raise ValidationError(
                f"region {name!r} needs a name and exactly one selector: "
                "vertex_indices, y_band_m, or bounds_m"
            )
        selector_name = selectors[0]
        raw_selector = entry[selector_name]
        if selector_name == "vertex_indices":
            indices = _region_vertex_indices(name, raw_selector, garment.n_vertices)
            selector: Dict[str, object] = {"vertex_indices": list(raw_selector)}
        else:
            bounds = _region_bounds(name, selector_name, raw_selector)
            if selector_name == "y_band_m":
                mask = (garment.vertices[:, 1] >= bounds[0]) & (
                    garment.vertices[:, 1] <= bounds[1]
                )
            else:
                mask = np.all(
                    (garment.vertices >= bounds[0]) & (garment.vertices <= bounds[1]),
                    axis=1,
                )
            indices = np.flatnonzero(mask).astype(np.int64)
            selector = {selector_name: np.asarray(raw_selector).tolist()}
        definitions.append(RegionDefinition(name, selector, indices))
    return definitions


def _region_vertex_indices(name: str, raw: object, vertex_count: int) -> np.ndarray:
    if not isinstance(raw, list) or any(
        type(index) is not int or not 0 <= index < vertex_count for index in raw
    ):
        raise ValidationError(
            f"region {name!r}: vertex_indices must contain integers in "
            f"[0, {vertex_count - 1}]"
        )
    if len(set(raw)) != len(raw):
        raise ValidationError(f"region {name!r}: duplicate vertex indices")
    return np.asarray(raw, dtype=np.int64)


def _region_bounds(name: str, selector: str, raw: object) -> np.ndarray:
    expected = 2 if selector == "y_band_m" else (2, 3)
    try:
        bounds = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"region {name!r}: invalid {selector}") from exc
    if selector == "y_band_m":
        valid_shape = bounds.shape == (expected,)
    else:
        valid_shape = bounds.shape == expected
    if not valid_shape or not np.all(np.isfinite(bounds)):
        raise ValidationError(f"region {name!r}: invalid {selector} shape or values")
    if selector == "y_band_m":
        if bounds[0] > bounds[1]:
            raise ValidationError(f"region {name!r}: y_band_m minimum exceeds maximum")
    elif np.any(bounds[0] > bounds[1]):
        raise ValidationError(f"region {name!r}: bounds_m minimum exceeds maximum")
    return bounds
