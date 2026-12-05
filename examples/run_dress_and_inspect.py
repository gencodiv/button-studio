"""Example: run the dress-and-inspect pipeline from Python.

Usage:
    python examples/run_dress_and_inspect.py [out_dir]

Writes ``report.json`` and ``dress.glb`` and prints the clearance summary.
"""

import sys

from button_studio import GarmentSpec, InspectConfig, dress_and_inspect, make_mannequin

out_dir = sys.argv[1] if len(sys.argv) > 1 else "example-out"

out = dress_and_inspect(
    out_dir,
    body=make_mannequin(),
    spec=GarmentSpec(ease_mm=12.0),
    config=InspectConfig(face_sample_scheme="centroid"),
)

print("verdict:", "PASS" if out.result.passed else "FAIL")
print("clearance (mm):", {k: round(v, 4) for k, v in out.result.percentiles_mm().items()})
print("classification:", out.result.classification_counts())
print("region report (mm):")
for name, q in out.result.region_report().items():
    print(f"  {name:8s} min={q['min']:.4f} p50={q['p50']:.4f} max={q['max']:.4f}")
print("digest:", out.report["provenance"]["digest"])
print("wrote:", out.report_path, out.glb_path)
