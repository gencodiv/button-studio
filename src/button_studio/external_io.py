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
    rotated = raw @ rotation.T
    if unit == "mm":
        converted = rotated / 1000.0
    elif unit == "cm":
        converted = rotated / 100.0
    else:
        converted = rotated
    normalized = np.ascontiguousarray(converted, dtype=np.float64)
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
    referenced = np.unique(mesh.faces)
    if referenced.size != mesh.n_vertices:
        count = mesh.n_vertices - referenced.size
        raise ValidationError(
            f"{mesh.name}: {count} unreferenced vertex/vertices; external meshes "
            "must contain only vertices used by faces"
        )
    return mesh, normalization


def _read_obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    vertices: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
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


def _parse_gltf_version(value: object) -> Optional[Tuple[int, int]]:
    if not isinstance(value, str):
        return None
    parts = value.split(".")
    if len(parts) != 2 or not all(part.isascii() and part.isdigit() for part in parts):
        return None
    return int(parts[0]), int(parts[1])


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
    if not isinstance(gltf, dict):
        raise ValidationError(f"{path}: GLB JSON root must be an object")
    asset = gltf.get("asset")
    if not isinstance(asset, dict):
        raise ValidationError(f"{path}: GLB JSON requires an asset object")
    parsed_version = _parse_gltf_version(asset.get("version"))
    if parsed_version is None or parsed_version[0] != 2:
        raise ValidationError(
            f"{path}: unsupported glTF asset version {asset.get('version')!r} (expected 2.x)"
        )
    if "minVersion" in asset:
        parsed_min = _parse_gltf_version(asset["minVersion"])
        if parsed_min is None or parsed_min != (2, 0) or parsed_min > parsed_version:
            raise ValidationError(
                f"{path}: unsupported glTF asset minVersion {asset['minVersion']!r} (expected '2.0')"
            )
    if gltf.get("extensionsRequired"):
        raise ValidationError(f"{path}: required GLB extensions are not supported")
    buffers = gltf.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1:
        raise ValidationError(f"{path}: clean GLB requires exactly one BIN buffer")
    buffer = buffers[0]
    if not isinstance(buffer, dict) or "uri" in buffer:
        raise ValidationError(f"{path}: external GLB buffers are not supported")
    if type(buffer.get("byteLength")) is not int or not (
        0 <= buffer["byteLength"] <= len(bin_data)
    ):
        raise ValidationError(f"{path}: invalid GLB BIN buffer length")

    meshes = gltf.get("meshes")
    if not isinstance(meshes, list) or len(meshes) != 1 or not isinstance(meshes[0], dict):
        raise ValidationError(f"{path}: clean GLB must contain exactly one mesh")
    nodes = gltf.get("nodes")
    if not isinstance(nodes, list) or any(not isinstance(node, dict) for node in nodes):
        raise ValidationError(f"{path}: invalid GLB node list")
    for node in nodes:
        children = node.get("children", [])
        if not isinstance(children, list) or any(
            type(child) is not int or not 0 <= child < len(nodes) for child in children
        ):
            raise ValidationError(f"{path}: invalid GLB child node reference")
        if "mesh" in node and (
            type(node["mesh"]) is not int or not 0 <= node["mesh"] < len(meshes)
        ):
            raise ValidationError(f"{path}: invalid GLB mesh node reference")
    mesh_nodes = [index for index, node in enumerate(nodes) if node.get("mesh") == 0]
    if len(mesh_nodes) != 1:
        raise ValidationError(f"{path}: clean GLB mesh must be referenced by one node")
    mesh_node_index = mesh_nodes[0]
    mesh_node = nodes[mesh_node_index]
    if any(key in mesh_node for key in ("matrix", "translation", "rotation", "scale")):
        raise ValidationError(f"{path}: clean GLB node transforms are not supported")
    if any(key in mesh_node for key in ("skin", "weights", "extensions")):
        raise ValidationError(f"{path}: clean GLB deformation and node extensions are not supported")
    if meshes[0].get("weights") or meshes[0].get("extensions"):
        raise ValidationError(f"{path}: clean GLB deformation and mesh extensions are not supported")
    if any(mesh_node_index in node.get("children", []) for node in nodes):
        raise ValidationError(f"{path}: clean GLB mesh node must be a scene root")
    scene_index = gltf.get("scene", 0)
    scenes = gltf.get("scenes")
    scene_roots = (
        scenes[scene_index].get("nodes", [])
        if isinstance(scenes, list)
        and type(scene_index) is int
        and 0 <= scene_index < len(scenes)
        and isinstance(scenes[scene_index], dict)
        else None
    )
    if not isinstance(scene_roots, list) or any(
        type(root) is not int or not 0 <= root < len(nodes) for root in scene_roots
    ):
        raise ValidationError(f"{path}: invalid GLB scene root reference")
    if mesh_node_index not in scene_roots:
        raise ValidationError(f"{path}: clean GLB mesh node must be a scene root")

    all_positions: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    position_blocks: Dict[int, Tuple[np.ndarray, int]] = {}
    vertex_offset = 0
    primitives = meshes[0].get("primitives")
    if not isinstance(primitives, list) or not primitives:
        raise ValidationError(f"{path}: clean GLB mesh has no primitives")
    for primitive in primitives:
        if not isinstance(primitive, dict):
            raise ValidationError(f"{path}: invalid GLB primitive")
        if primitive.get("mode", 4) != 4 or "indices" not in primitive:
            raise ValidationError(
                f"{path}: clean GLB requires indexed triangle primitives"
            )
        if primitive.get("extensions"):
            raise ValidationError(f"{path}: GLB primitive extensions are not supported")
        if primitive.get("targets"):
            raise ValidationError(f"{path}: GLB morph targets are not supported")
        attributes = primitive.get("attributes")
        if not isinstance(attributes, dict) or "POSITION" not in attributes:
            raise ValidationError(f"{path}: GLB primitive has no POSITION accessor")
        position_id = attributes["POSITION"]
        _validate_accessor_reference(gltf, position_id)
        if position_id in position_blocks:
            positions, position_offset = position_blocks[position_id]
        else:
            positions = _read_glb_accessor(
                gltf, bin_data, position_id, "VEC3", 5126
            )
            position_offset = vertex_offset
            position_blocks[position_id] = (positions, position_offset)
            all_positions.append(positions.astype(np.float64))
            vertex_offset += positions.shape[0]
        indices = _read_glb_accessor(
            gltf, bin_data, primitive["indices"], "SCALAR", None
        ).reshape(-1)
        if indices.size % 3:
            raise ValidationError(f"{path}: GLB triangle index count is not divisible by 3")
        if np.any(indices >= positions.shape[0]):
            raise ValidationError(
                f"{path}: GLB primitive index exceeds its POSITION accessor"
            )
        all_faces.append(indices.reshape(-1, 3).astype(np.int64) + position_offset)
    return np.concatenate(all_positions), np.concatenate(all_faces)


def _validate_accessor_reference(gltf: Dict[str, object], accessor_index: int) -> None:
    accessors = gltf.get("accessors")
    if (
        type(accessor_index) is not int
        or not isinstance(accessors, list)
        or not 0 <= accessor_index < len(accessors)
    ):
        raise ValidationError(f"invalid GLB accessor reference {accessor_index!r}")


def _read_glb_accessor(
    gltf: Dict[str, object],
    bin_data: bytes,
    accessor_index: int,
    expected_type: str,
    expected_component: Optional[int],
) -> np.ndarray:
    try:
        _validate_accessor_reference(gltf, accessor_index)
        accessor = gltf["accessors"][accessor_index]
        if not isinstance(accessor, dict):
            raise ValidationError("GLB accessor must be an object")
        if accessor.get("sparse"):
            raise ValidationError("sparse GLB accessors are not supported")
        if accessor.get("type") != expected_type:
            raise ValidationError(f"expected GLB accessor type {expected_type}")
        component_type = accessor.get("componentType")
        if expected_component is not None and component_type != expected_component:
            raise ValidationError("GLB POSITION accessors must contain float32 values")
        dtypes = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
        if component_type not in dtypes or (
            expected_component is None and component_type == 5126
        ):
            raise ValidationError("unsupported GLB accessor component type")
        views = gltf.get("bufferViews")
        view_index = accessor.get("bufferView")
        if (
            type(view_index) is not int
            or not isinstance(views, list)
            or not 0 <= view_index < len(views)
        ):
            raise ValidationError("invalid GLB buffer view reference")
        view = views[view_index]
        if not isinstance(view, dict) or view.get("buffer", 0) != 0:
            raise ValidationError("clean GLB supports only buffer zero")
        count = accessor.get("count")
        if type(count) is not int or count <= 0:
            raise ValidationError("invalid GLB accessor count")
        components = 3 if expected_type == "VEC3" else 1
        dtype = np.dtype(dtypes[component_type])
        tight_stride = components * dtype.itemsize
        stride = view.get("byteStride", tight_stride)
        view_offset = view.get("byteOffset", 0)
        view_length = view.get("byteLength")
        accessor_offset = accessor.get("byteOffset", 0)
        if any(type(value) is not int for value in (stride, view_offset, view_length, accessor_offset)):
            raise ValidationError("invalid GLB accessor integer layout")
        if stride < tight_stride or min(view_offset, view_length, accessor_offset) < 0:
            raise ValidationError("invalid GLB accessor layout")
        view_end = view_offset + view_length
        if view_end > gltf["buffers"][0]["byteLength"]:
            raise ValidationError("GLB buffer view exceeds the declared BIN buffer")
        start = view_offset + accessor_offset
        length = (count - 1) * stride + tight_stride
        if start + length > view_end:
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
    with open(path, "r", encoding="utf-8-sig") as handle:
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
            selector = {selector_name: bounds.tolist()}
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
    if selector == "y_band_m":
        valid_json = isinstance(raw, list) and len(raw) == 2 and all(
            type(value) in (int, float) for value in raw
        )
        expected_shape = (2,)
    else:
        valid_json = isinstance(raw, list) and len(raw) == 2 and all(
            isinstance(corner, list)
            and len(corner) == 3
            and all(type(value) in (int, float) for value in corner)
            for corner in raw
        )
        expected_shape = (2, 3)
    if not valid_json:
        raise ValidationError(f"region {name!r}: {selector} must contain JSON numbers")
    bounds = np.asarray(raw, dtype=np.float64)
    if bounds.shape != expected_shape or not np.all(np.isfinite(bounds)):
        raise ValidationError(f"region {name!r}: invalid {selector} shape or values")
    if selector == "y_band_m":
        if bounds[0] > bounds[1]:
            raise ValidationError(f"region {name!r}: y_band_m minimum exceeds maximum")
    elif np.any(bounds[0] > bounds[1]):
        raise ValidationError(f"region {name!r}: bounds_m minimum exceeds maximum")
    return bounds
