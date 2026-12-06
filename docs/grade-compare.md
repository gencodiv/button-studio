# Grade compare — multi-size graded fit comparison

`grade-compare` answers one question across a size run: **does every graded
size fit its body, and how does fit change from size to size?** It is a thin
aggregation layer over the existing external inspection pipeline — every
per-size number (clearance, exact surface intersections, region metrics, gate
verdicts, report digest) is produced by the same `inspect-meshes` code path,
unchanged. No measurement is redefined.

## CLI

```bash
# From a JSON manifest:
button-studio grade-compare \
  --manifest examples/grade_manifest.json \
  --out-dir out-grade \
  --json out-grade/comparison.json

# From paired inputs (repeat --size; --unit and --up-axis are required;
# splits on the first ':' after '=', so use --manifest for paths containing ':'):
button-studio grade-compare \
  --size S=body_S.obj:garment_S.obj \
  --size M=body_M.obj:garment_M.obj \
  --unit mm --up-axis z \
  --out-dir out-grade --json comparison.json
```

Each size writes `size-<name>.report.json` into `--out-dir` (default
`out-grade`); `--out-glb` additionally writes `size-<name>.glb` with the
usual clearance colours and extras. `--json` writes the structured
comparison report; the text table always goes to stdout.

Exit codes: `0` when every size passes its gates, `1` when any size fails
(or on any typed input error), `2` for argparse usage errors.

## Manifest format

```json
{
  "schema_version": "button-studio-grade-manifest/1",
  "unit": "mm",
  "up_axis": "z",
  "regions": "external_regions.json",
  "sizes": [
    {"size": "S", "body": "external_body_box_mm_zup.obj", "garment": "grade_garment_s_5mm_mm_zup.obj"},
    {"size": "M", "body": "external_body_box_mm_zup.obj", "garment": "external_garment_box_10mm_mm_zup.obj"},
    {"size": "L", "body": "external_body_box_mm_zup.obj", "garment": "grade_garment_l_15mm_mm_zup.obj"}
  ]
}
```

* `sizes` is a non-empty list. Each entry needs `size`, `body`, `garment`;
  `unit`, `up_axis`, and `regions` are optional per entry.
* Top-level `unit`, `up_axis`, and `regions` act as defaults for entries
  that omit them. `units` is accepted as an alias of `unit` (conflicting
  values are rejected).
* Relative `body`, `garment`, and `regions` paths resolve against the
  manifest's directory.
* Size names must be non-empty, unique, and free of path separators
  (they become file names). Units are `m`, `cm`, `mm`; up-axes are `y`, `z`.
* Unknown keys, duplicate names, missing fields, and malformed JSON are
  rejected with typed `ValidationError`s — nothing is silently repaired.

The shipped example (`examples/grade_manifest.json`) grades three garment
boxes (5, 10, 15 mm per-face ease) over the same 2 m body box. Every size
passes; vertex clearance is `sqrt(3) × ease` at every corner.

## Comparison report

Schema `button-studio-grade-comparison/1`. Deterministic — no wall-clock
time, stable byte-for-byte across runs, with a SHA-256 provenance digest
computed over the canonical JSON payload like the single-size reports.

* `sizes[]` — per size: `verdict`, `failing_gates`, body/garment identity
  (name, SHA-256, counts), `vertex_clearance` statistics
  (`min/median/p05/p95/max_mm`, penetration count), exact
  `surface_intersection_pair_count`, self-intersection count,
  `vertices_outside_body_box`, `regions` summaries, `worst_region`, and the
  per-size `report_digest` (identical to running `inspect-meshes` on that
  pair alone).
* `worst_region` — the region with the smallest minimum clearance; exact
  ties keep region-file order. `null` when no regions are defined or all
  regions are empty.
* `deltas[]` — consecutive sizes in manifest order: `min_clearance_delta_mm`,
  `median_clearance_delta_mm`, `penetration_vertex_count_delta`,
  `surface_intersection_pair_count_delta`,
  `garment_self_intersection_pair_count_delta` (each `to − from`).
* `overall` — `passed`, `size_count`, `passed_count`, `failing_sizes`.

## Python API

```python
from button_studio import GradeSize, compare_grades, load_grade_manifest

manifest = "examples/grade_manifest.json"
sizes = load_grade_manifest(manifest)
# or build them directly:
# sizes = [GradeSize("S", "body.obj", "garment_S.obj", "mm", "z"), ...]

out = compare_grades(sizes, "out-grade", manifest_path=manifest)
print(out.passed)                       # overall gate verdict
print(out.report["deltas"])             # size-to-size deltas
print(out.report["sizes"][0]["worst_region"])
```

`compare_grades` checks every size's input paths (`body`, `garment`, and
`regions`), plus `manifest_path` when supplied, against every requested
per-size output path (`.report.json` and optional `--out-glb` `.glb`) before
writing a single file, refusing any alias with a typed `ValidationError`. The
CLI passes `--manifest` automatically and additionally preflights `--json`
against all inputs (including the manifest) and per-size outputs before
calling `compare_grades`. `button_studio.grade.write_comparison_report`
enforces the same full alias check when given `write_glb` and `manifest_path`.

## Guarantees

The comparison inherits the gauge's contracts verbatim: collision gates are
exact whole-surface guarantees, clearance is a vertex sample measurement,
and the two signals stay separate (see the README's "Guarantees vs.
sampling"). A size whose garment sits entirely inside its body fails
`min_clearance` even with zero surface intersections; a size whose surface
pierces the body fails the intersection gate even when every vertex has
positive clearance.
