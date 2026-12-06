"""Minimal binary glTF 2.0 (GLB) writer and reader, no runtime dependency.

The writer emits a single ``.glb`` with two meshes — ``garment`` (carrying a
``COLOR_0`` vertex-color clearance map) and ``body`` (flat neutral colour) —
in metres, ``y up, +z front``, double-sided, with smooth vertex normals. The
reader parses the GLB back so tests can *read back* the exported geometry and
confirm that marked regions correspond to the expected surfaces.

The clearance ramp is signed and fixed:

* blue  = ease (positive clearance),
* white = contact (|clearance| within tolerance),
* red   = penetration (negative clearance).
"""

from __future__ import annotations

import json
import struct
from typing import Dict, List, Optional

import numpy as np

from .mesh import Mesh, ValidationError, vertex_normals
from .units import m_to_mm

GLTF_MAGIC = 0x46546C67
GLTF_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

#: Clearance magnitude (mm) that saturates the colour ramp.
COLOR_SCALE_MM = 20.0

BODY_COLOR = np.array([0.86, 0.86, 0.86], dtype=np.float32)  # neutral grey


def clearance_to_color(sdf_m: np.ndarray) -> np.ndarray:
    """Map signed clearance (m) to an (N, 3) float32 colour ramp."""
    mm = m_to_mm(np.asarray(sdf_m, dtype=np.float64))
    t = np.clip(mm / COLOR_SCALE_MM, -1.0, 1.0)  # -1 = deep penetration, +1 = deep ease
    # white at 0, blue (0,0,1) at +1, red (1,0,0) at -1.
    r = np.where(t >= 0.0, 1.0 - t, 1.0)
    g = np.where(t >= 0.0, 1.0 - t, 1.0 + t)
    b = np.where(t >= 0.0, 1.0, 1.0 + t)
    return np.stack([r, g, b], axis=1).astype(np.float32)


def _pad4(n: int) -> int:
    return (n + 3) & ~3


class _Primitive:
    def __init__(self, name: str, positions: np.ndarray, indices: np.ndarray, colors: np.ndarray):
        self.name = name
        raw_positions = np.asarray(positions, dtype=np.float64)
        if not np.all(np.isfinite(raw_positions)) or np.any(
            np.abs(raw_positions) > np.finfo(np.float32).max
        ):
            raise ValidationError("GLB positions must be finite float32 values")
        self.positions = np.ascontiguousarray(raw_positions, dtype=np.float32)
        self.indices = np.ascontiguousarray(indices, dtype=np.uint32)
        quantized_triangles = self.positions.astype(np.float64)[self.indices]
        area_normals = np.cross(
            quantized_triangles[:, 1] - quantized_triangles[:, 0],
            quantized_triangles[:, 2] - quantized_triangles[:, 0],
        )
        if np.any(np.linalg.norm(area_normals, axis=1) == 0.0):
            raise ValidationError(
                f"{name}: float32 quantization makes a GLB triangle degenerate"
            )
        self.colors = np.ascontiguousarray(colors, dtype=np.float32)
        self.normals = None  # set later


def _export_normals(mesh: Mesh) -> np.ndarray:
    normals = vertex_normals(mesh.vertices, mesh.faces)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(normals)) or np.any(lengths == 0.0):
        raise ValidationError(
            f"{mesh.name}: GLB export requires a non-zero finite normal at every vertex"
        )
    return np.ascontiguousarray(normals, dtype=np.float32)


def write_glb(
    garment: Mesh,
    garment_colors: np.ndarray,
    body: Mesh,
    path: str,
    garment_extras: Optional[Dict[str, object]] = None,
) -> None:
    """Write a two-mesh GLB with colours and optional numerical garment extras."""
    gprim = _Primitive("garment", garment.vertices, garment.faces, garment_colors)
    bprim = _Primitive("body", body.vertices, body.faces, np.tile(BODY_COLOR, (body.n_vertices, 1)))
    gprim.normals = _export_normals(garment)
    bprim.normals = _export_normals(body)
    data = _build_glb([gprim, bprim], garment_extras=garment_extras)
    with open(path, "wb") as fh:
        fh.write(data)


def _build_glb(
    primitives: List[_Primitive],
    garment_extras: Optional[Dict[str, object]] = None,
) -> bytes:
    # Lay out the BIN chunk.
    bin_parts: List[bytes] = []
    json_chunks = {
        "asset": {"version": "2.0", "generator": "button-studio"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(primitives)))}],
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }

    for pi, prim in enumerate(primitives):
        json_chunks["nodes"].append({"mesh": pi, "name": prim.name})

        def pack(arr: np.ndarray, target: Optional[int]) -> int:
            """Append an array to the BIN and return its global bufferView index."""
            raw = arr.tobytes()
            offset = sum(len(p) for p in bin_parts)
            bin_parts.append(raw)
            bin_parts.append(b"\x00" * (_pad4(len(raw)) - len(raw)))
            json_chunks["bufferViews"].append(
                {
                    "buffer": 0,
                    "byteOffset": offset,
                    "byteLength": len(raw),
                    "target": target,
                }
            )
            return len(json_chunks["bufferViews"]) - 1

        pos_view = pack(prim.positions, 34962)
        nrm_view = pack(prim.normals, 34962)
        col_view = pack(prim.colors, 34962)

        n = prim.positions.shape[0]
        attributes = {
            "POSITION": len(json_chunks["accessors"]),
            "NORMAL": len(json_chunks["accessors"]) + 1,
            "COLOR_0": len(json_chunks["accessors"]) + 2,
        }
        json_chunks["accessors"].extend(
            [
                _position_accessor(pos_view, n, prim.positions),
                _vec3_accessor(nrm_view, n),
                _vec3_accessor(col_view, n),
            ]
        )

        idx_raw = prim.indices.tobytes()
        idx_offset = sum(len(p) for p in bin_parts)
        bin_parts.append(idx_raw)
        bin_parts.append(b"\x00" * (_pad4(len(idx_raw)) - len(idx_raw)))
        json_chunks["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": idx_offset,
                "byteLength": len(idx_raw),
                "target": 34963,
            }
        )
        json_chunks["accessors"].append(
            {
                "bufferView": len(json_chunks["bufferViews"]) - 1,
                "componentType": 5125,
                "count": prim.indices.shape[0] * 3,
                "type": "SCALAR",
                "max": [int(prim.indices.max())],
                "min": [int(prim.indices.min())],
            }
        )

        json_chunks["meshes"].append(
            {
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": len(json_chunks["accessors"]) - 1,
                        "mode": 4,
                    }
                ]
            }
        )
        if pi == 0 and garment_extras is not None:
            json_chunks["meshes"][-1]["extras"] = {
                "button_studio": garment_extras
            }

    bin_data = b"".join(bin_parts)
    json_chunks["buffers"] = [{"byteLength": len(bin_data)}]

    json_bytes = json.dumps(
        json_chunks, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    json_bytes += b" " * (_pad4(len(json_bytes)) - len(json_bytes))

    total = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    header = struct.pack("<III", GLTF_MAGIC, GLTF_VERSION, total)
    json_header = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    bin_header = struct.pack("<II", len(bin_data), CHUNK_BIN)
    return header + json_header + json_bytes + bin_header + bin_data


def _position_accessor(buffer_view: int, count: int, positions: np.ndarray) -> dict:
    mn = positions.min(axis=0).tolist()
    mx = positions.max(axis=0).tolist()
    return {
        "bufferView": buffer_view,
        "componentType": 5126,
        "count": count,
        "type": "VEC3",
        "min": mn,
        "max": mx,
    }


def _vec3_accessor(buffer_view: int, count: int) -> dict:
    return {
        "bufferView": buffer_view,
        "componentType": 5126,
        "count": count,
        "type": "VEC3",
    }


def read_glb(path: str) -> Dict[str, Dict[str, object]]:
    """Parse a Button Studio GLB and return geometry, colors, and extras."""
    with open(path, "rb") as fh:
        data = fh.read()

    magic, version, _ = struct.unpack("<III", data[:12])
    if magic != GLTF_MAGIC or version != GLTF_VERSION:
        raise ValueError("not a glTF 2.0 GLB file")

    off = 12
    json_bytes = None
    bin_data = None
    while off < len(data):
        length, ctype = struct.unpack("<II", data[off : off + 8])
        chunk = data[off + 8 : off + 8 + length]
        if ctype == CHUNK_JSON:
            json_bytes = chunk
        elif ctype == CHUNK_BIN:
            bin_data = chunk
        off += 8 + length

    gltf = json.loads(json_bytes.decode("utf-8"))
    buffer = bin_data

    out: Dict[str, Dict[str, object]] = {}
    for mesh, node in zip(gltf["meshes"], gltf["nodes"]):
        name = node.get("name", "mesh")
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]

        def read_accessor(idx: int):
            acc = gltf["accessors"][idx]
            view = gltf["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0)
            end = start + view["byteLength"]
            raw = buffer[start:end]
            component_type = acc["componentType"]
            n = acc["count"]
            if acc["type"] == "VEC3" and component_type == 5126:
                return np.frombuffer(raw, dtype=np.float32, count=n * 3).reshape(n, 3)
            if acc["type"] == "SCALAR" and component_type == 5125:
                return np.frombuffer(raw, dtype=np.uint32, count=n)
            raise ValueError(f"unsupported accessor {idx}")

        positions = read_accessor(attrs["POSITION"])
        indices = read_accessor(prim["indices"]).reshape(-1, 3)
        colors = read_accessor(attrs["COLOR_0"]) if "COLOR_0" in attrs else None
        out[name] = {
            "positions": positions,
            "indices": indices,
            "colors": colors,
            "extras": mesh.get("extras"),
        }
    return out
