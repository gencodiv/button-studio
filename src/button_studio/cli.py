"""Command-line interface for Button Studio."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .body import make_mannequin
from .garment import GarmentSpec
from .inspect import InspectConfig
from .mesh import Mesh, ValidationError, validate_body
from .pipeline import dress_and_inspect


def _print_summary(out) -> None:
    r = out.result
    p = r.percentiles_mm()
    print(f"verdict: {'PASS' if r.passed else 'FAIL'}")
    print(
        "clearance (mm): "
        f"min={p['min']:.4f} p5={p['p5']:.4f} p50={p['p50']:.4f} "
        f"p95={p['p95']:.4f} max={p['max']:.4f}"
    )
    if r.region_names:
        print("region clearance (mm):")
        rep = r.region_report()
        for name in r.region_names:
            if name in rep:
                q = rep[name]
                print(f"  {name:8s} min={q['min']:8.4f} p50={q['p50']:8.4f} max={q['max']:8.4f}")
    print(f"digest: {out.report['provenance']['digest']}")
    print(f"outputs: {out.report_path}, {out.glb_path}")
    if r.failing_gates:
        print("failing gates: " + ", ".join(r.failing_gates))


def cmd_dress_and_inspect(args: argparse.Namespace) -> int:
    spec = GarmentSpec(
        y_min_mm=args.y_min_mm,
        y_max_mm=args.y_max_mm,
        ease_mm=args.ease_mm,
    )
    config = InspectConfig(face_sample_scheme=args.face_samples)
    body = make_mannequin() if args.body == "mannequin" else None
    out = dress_and_inspect(args.out, body=body, spec=spec, config=config)
    _print_summary(out)
    return 0 if out.result.passed else 1


def cmd_validate_body(args: argparse.Namespace) -> int:
    with open(args.mesh_json, "r") as fh:
        data = json.load(fh)
    raw_vertices = data["vertices"]
    if not isinstance(raw_vertices, list) or any(
        not isinstance(row, list) or len(row) != 3
        or any(type(value) not in (int, float) for value in row)
        for row in raw_vertices
    ):
        raise ValidationError("vertices must be triples of numbers")
    vertices = np.asarray(raw_vertices, dtype=np.float64)
    raw_faces = data["faces"]
    if not isinstance(raw_faces, list) or any(
        not isinstance(face, list) or len(face) != 3
        or any(type(index) is not int or not 0 <= index < len(vertices) for index in face)
        for face in raw_faces
    ):
        print("FAIL: each face must contain three integer vertex indices in range")
        return 1
    faces = np.asarray(raw_faces, dtype=np.int64)
    region_names = data.get("region_names")
    if region_names is not None and (
        not isinstance(region_names, list)
        or any(not isinstance(name, str) for name in region_names)
    ):
        raise ValidationError("region_names must be a list of strings")
    region = None
    if "region" in data:
        labels = data["region"]
        if not isinstance(labels, list) or len(labels) != len(vertices) or any(
            type(label) is not int or label < 0
            or (region_names is not None and label >= len(region_names)) for label in labels
        ):
            raise ValidationError("region must contain one valid integer label per vertex")
        region = np.asarray(labels, dtype=np.int64)
    mesh = Mesh(vertices=vertices, faces=faces, region=region, region_names=region_names)
    try:
        facts = validate_body(mesh)
    except ValidationError as exc:
        print(f"FAIL: {exc}")
        return 1
    print("PASS: valid closed, outward-oriented body mesh")
    for k, v in facts.items():
        print(f"  {k}: {v}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="button-studio",
        description="Deterministic signed-distance gauge for 3D garment fitting.",
    )
    parser.add_argument("--version", action="version", version=f"button-studio {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    di = sub.add_parser("dress-and-inspect", help="run the dress-and-inspect pipeline")
    di.add_argument("--out", default="out", help="output directory (default: out)")
    di.add_argument("--ease-mm", type=float, default=12.0, help="ease offset in mm")
    di.add_argument("--y-min-mm", type=float, default=500.0)
    di.add_argument("--y-max-mm", type=float, default=1250.0)
    di.add_argument("--face-samples", choices=["centroid", "none"], default="centroid")
    di.add_argument("--body", choices=["mannequin"], default="mannequin")
    di.set_defaults(func=cmd_dress_and_inspect)

    vb = sub.add_parser("validate-body", help="validate a body mesh from a JSON file")
    vb.add_argument("mesh_json", help="JSON file with 'vertices' and 'faces' arrays (metres)")
    vb.set_defaults(func=cmd_validate_body)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, OverflowError, TypeError) as exc:
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
