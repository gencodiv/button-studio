<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/button-studio-header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/button-studio-header-light.svg">
    <img alt="Button Studio — Deterministic signed-distance gauge in Python and NumPy for 3D garment fitting over closed outward-oriented meshes" src="assets/button-studio-header-light.svg" width="800">
  </picture>
</div>

<p align="center">
  <a href="#status">Status</a> ·
  <a href="#what-it-ships">Pipeline</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#graded-size-comparison">Grades</a> ·
  <a href="#units-and-scale">Units</a> ·
  <a href="#testing-and-tolerance">Tests</a> ·
  <a href="ADR.md">ADR</a>
</p>

Fit and inspect synthetic or external 3D garments with a deterministic
signed-distance gauge.

Button Studio answers one question reproducibly: **does a given garment fit a
given body, and by how much?** "Fit" is a pure geometry measurement — the
*signed distance* from a closed body surface to a garment surface:

* `sdf > 0` → **ease** (the garment floats over the body),
* `sdf = 0` → **contact** (the garment touches the body),
* `sdf < 0` → **penetration** (the garment sinks into the body).

It is computed in-process with `numpy`: no GPU, no cloth solver, and no fabric
parameters. The measurement is deterministic — the same inputs produce the
same numbers on any machine.

## Status

The Python library measures signed distance from a synthetic mannequin or an external closed body mesh. The CLI inspects garments, compares graded size runs, and exports clearance reports and colour-coded GLBs with numerical extras.

<p align="center">
  <img src="assets/button-studio-3d.png" alt="Three-panel 3D WebGL render from button_studio: watertight 2,306-vertex synthetic mannequin with height-band regions (hem, hip, waist, bust, neck), +12 mm normal-offset ease shell with SDF contour rings, and verified SignedDistanceField query vectors showing +162.66 mm ease at [0, 1.15, 0.30] and -116.47 mm interior penetration at [0, 0.90, 0.00]" width="840">
</p>

## What it ships

A real, runnable **dress-and-inspect** pipeline:

1. **Resolve body** — a synthetic, deterministic dress-form mannequin (a
   surface of revolution, closed and outward-oriented by construction), or an
   analytic sphere/box for tests. Bodies are validated *fail-closed*: an open,
   non-manifold (edges or vertex links), degenerate, inverted, disconnected,
   pinched, self-intersecting, or non-finite body is refused, never
   "repaired".
2. **Build garment** — a height band of the body offset outward by an explicit
   ease (metres internally, millimetres at the boundary).
3. **Dress** — deterministic geometric placement: `body_vertex + ease ·
   outward_normal`. This is a stylised *reference* fit, not cloth physics.
4. **Inspect** — the independent checker recomputes every number from vertex
   positions and topology only. It separates:
   * **Collision guarantees** (exact, sampling-independent):
     `body_garment_intersecting_triangles` and
     `garment_self_intersecting_triangles` (Möller 1997 triangle-triangle
     intersection, reliable float64 same-side culling followed by exact
     rational predicates; adjacent
     pairs are tested for intersection
     *beyond* their shared vertex/edge, not exempted).
   * **Sampled measurements**: signed clearance at garment vertices **plus**
     per-face centroids, reported as `min/p5/p50/p95/max` and region-masked.
     The sign is the primary normal test checked against winding-number
     membership; membership is authoritative, and disagreements are reported
     as `sign_disagreement_samples`.
5. **Export** — a binary glTF 2.0 (`.glb`) with a `COLOR_0` clearance map
   (blue = ease, white = contact, red = penetration) on the garment, plus a
   machine- and human-readable `report.json` with a deterministic digest.
   External inspection also stores unsaturated vertex clearances, region
   definitions, and region metrics in `extras.button_studio`.
6. **Assert** — a reproducibility contract (the digest is stable across runs
   and platforms; a frozen expected digest is asserted in the tests).

The baseline instrument underneath: `SignedDistanceField` (exact
point-to-triangle magnitude; winding-number membership fallback; zero
reserved for genuine contact), `validate_body` / `validate_garment`,
`make_mannequin`, `Mesh` (float64, metres, `y up, +z front`, SHA-256 content
hash), exact triangle–triangle intersection and a deterministic BVH.

## Install

DrapeGauge is now Button Studio. The package name is `button-studio` and the Python import is `button_studio`.

Requires Python ≥ 3.9 and `numpy` ≥ 1.22. CI runs the suite on Python 3.11
and 3.12, and smoke-tests the built wheel.

```bash
git clone https://github.com/gencodiv/button-studio.git
cd button-studio
python -m venv .venv && . .venv/bin/activate
pip install .
button-studio --version
```

For a clean development install (editable, with test dependencies):

```bash
pip install -e '.[test]'
pytest -q
```

## Quick start

```bash
# Default dress-and-inspect (12 mm ease over the mannequin's hip→bust band):
button-studio dress-and-inspect --out out
```

This writes `out/report.json` and `out/dress.glb` and prints a summary:

```
verdict: PASS
clearance (mm): min=11.9712 p5=11.9720 p50=11.9744 p95=12.0000 max=12.0000
region clearance (mm):
  hip      min= 11.9712 p50= 11.9746 max= 12.0000
  waist    min= 11.9714 p50= 11.9743 max= 12.0000
  bust     min= 11.9730 p50= 11.9740 max= 12.0000
digest: d8e6572ba4c2a07ea49a26cfe2826351d479b156b268f3a965b9ecd6774d4285
outputs: out/report.json, out/dress.glb
```

Open `out/dress.glb` in any glTF viewer (e.g. <https://gltf-viewer.donmccurdy.com>)
to see the colour-coded clearance.

A **contact** placement (zero ease) and a **penetrating** placement (negative
ease) are one flag away:

```bash
button-studio dress-and-inspect --ease-mm 0    --out out-contact
button-studio dress-and-inspect --ease-mm -5   --out out-penetrate
```

> Contact (`ease = 0`) is a boundary state: the clearance measurement reports
> `0`, but the exact intersection gate flags the coincident surfaces — by
> design, a "fit" requires strictly positive ease. A penetrating placement
> fails the `min_clearance` gate and exits non-zero.

## External mesh inspection

`inspect-meshes` accepts an external watertight body and an open or closed
garment. Units and up-axis are mandatory; geometry is normalized once to
metres, Y-up, +Z-front. The Z-up conversion `(x,y,z) -> (x,z,-y)` has
determinant `+1` and never reverses face winding; Z-up input facing `-Y`
therefore faces `+Z` after normalization.

This repository includes an analytical MM/Z-up example: a 2 m closed box and a
concentric 2.02 m garment box. Each garment corner is 10 mm beyond the body on
all three axes, so its Euclidean vertex clearance is `sqrt(3) × 10 =
17.320508… mm`; the surfaces do not intersect.

```bash
button-studio inspect-meshes \
  --body examples/external_body_box_mm_zup.obj \
  --garment examples/external_garment_box_10mm_mm_zup.obj \
  --unit mm --up-axis z \
  --regions examples/external_regions.json \
  --out-report out/external-report.json \
  --out-glb out/external-fit.glb
```

Expected summary:

```
verdict: PASS
vertex clearance (mm): min=17.3205 median=17.3205 p05=17.3205 p95=17.3205
surface intersections: 0 triangle pair(s), 0 garment triangle(s)
```

The report keeps two independent signals:

* `vertex_clearance`: vertex-only signed-distance statistics (`min_mm`,
  `median_mm`, `p05_mm`, `p95_mm`, `max_mm`) and penetrating vertex
  indices/counts. `measurement_conventions` records the gate version and
  contact tolerance.
* `surface_intersections`: exact whole-triangle body/garment intersections.
  This catches a triangle whose interior pierces the body even when all three
  vertices have positive clearance.

An optional region file selects garment vertices by zero-based
`vertex_indices`, an inclusive canonical `y_band_m`, or inclusive canonical
`bounds_m`. Region coordinates always use normalized metres and Y-up. For
example:

```json
{
  "regions": [
    {"name": "chest", "y_band_m": [1.1, 1.3]},
    {"name": "shoulder", "bounds_m": [[-0.2, 1.3, -0.1], [0.2, 1.6, 0.1]]},
    {"name": "waist", "vertex_indices": [0, 1, 2]}
  ]
}
```

Each region reports the same distance fields plus
`penetration_vertex_count` and `surface_intersection_count`. Regions are
independent selectors and may overlap. An intersecting triangle belongs to a
region when at least one of its vertices is a member. Empty regions have null
distance statistics.

`COLOR_0` is only a visual aid and saturates at ±20 mm. Read
`extras.button_studio.vertex_clearance_mm` and
`extras.button_studio.regions` from the garment GLB mesh for numerical values;
these extras retain values beyond the colour limit.

## Graded size comparison

`grade-compare` compares a garment design across several sizes (S, M, L, …)
in one run. Every size goes through the unchanged `inspect-meshes` pipeline;
the command aggregates per-size metrics, gate verdicts, worst regions, and
consecutive size-to-size deltas into a deterministic comparison report.

```bash
button-studio grade-compare \
  --manifest examples/grade_manifest.json \
  --out-dir out-grade \
  --json out-grade/comparison.json
```

The shipped manifest grades three garment boxes (5, 10, 15 mm per-face ease)
over the same 2 m body box; every size passes and the minimum clearance grows
by `sqrt(3) × 5 mm` per step. Paired inputs work without a manifest:

```bash
button-studio grade-compare \
  --size S=body.obj:garment_S.obj --size M=body.obj:garment_M.obj \
  --unit mm --up-axis z --out-dir out-grade --json comparison.json
```

The text table prints per-size clearance, penetration counts, intersection
counts, and the worst region; `--json` writes the structured report
(`button-studio-grade-comparison/1`) with a provenance digest. Exit code is
`0` only when every size passes its gates. Full manifest schema, report
fields, and Python API (`compare_grades`, `load_grade_manifest`, `GradeSize`):
[`docs/grade-compare.md`](docs/grade-compare.md).

## Python API

```python
from button_studio import make_mannequin, GarmentSpec, InspectConfig, dress_and_inspect

out = dress_and_inspect("out", body=make_mannequin(),
                        spec=GarmentSpec(ease_mm=12.0),
                        config=InspectConfig(face_sample_scheme="centroid"))
print(out.result.percentiles_mm())
print(out.result.region_report())
print(out.result.classification_counts())
```

The baseline gauge alone:

```python
from button_studio import SignedDistanceField, make_mannequin, validate_body

body = make_mannequin()
validate_body(body)                 # raises ValidationError on any contract violation
sdf = SignedDistanceField(body)

# A point at bust height, 300 mm out along +z (the surface there is ~137 mm
# out), so the point floats ~163 mm clear of the body:
print(sdf.signed_distance([0.0, 1.15, 0.30]).distance)   # +0.16266... (metres)
# A point on the axis inside the body is penetration:
print(sdf.signed_distance([0.0, 0.9, 0.0]).distance)     # -0.11647... (metres)
```

## CLI reference

```
button-studio dress-and-inspect [--out DIR] [--ease-mm MM]
                                [--y-min-mm MM] [--y-max-mm MM]
                                [--face-samples {centroid,none}] [--body mannequin]

button-studio inspect-meshes --body BODY.obj --garment GARMENT.obj
                             --unit {m,cm,mm} --up-axis {y,z}
                             [--regions regions.json]
                             --out-report report.json [--out-glb fit.glb]

button-studio grade-compare (--manifest sizes.json |
                             --size NAME=BODY:GARMENT [--size ...]
                             --unit {m,cm,mm} --up-axis {y,z})
                            [--regions regions.json] [--out-dir DIR]
                            [--json comparison.json] [--out-glb]

button-studio validate-body <mesh.json>
```

`validate-body` reads a minimal JSON mesh `{"vertices": [[x,y,z],...],
"faces": [[i,j,k],...]}` (metres, `y up, +z front`) and reports pass/fail with
the exact reason — this is the public interface for exercising invalid-body
rejection.

## Units and scale

One convention, no silent conversions (see [`ADR.md`](ADR.md), "Units"):

| Quantity | Unit |
| --- | --- |
| 3D geometry, signed distances | metres (`y up, +z front`) |
| pattern/edge length, clearance, reports | millimetres |
| body landmark *input* | centimetres (EN 13402-3) |

Every stored value carries its unit in `report.json`; conversion happens
exactly once, at the boundary.

## Tolerances

Distances are measured against the **faceted mesh**, not a smooth profile.
The tolerances used and verified by the suite:

| Comparison | Tolerance |
| --- | --- |
| Box queries vs closed-form `box_sdf` (incl. face/edge/corner ties and contact) | 1e-12 m |
| Mannequin ring radii vs independent Catmull-Rom evaluation of the control table | 1e-12 m |
| Neck SDF queries vs independent capped-profile meridian minimum (48×48 mesh) | 2 mm (ring/chord discretisation) |
| README gauge example vs independent profile evaluation at bust height | 0.001 mm |
| Sphere mesh vs analytic `sphere_sdf` (128×64 mesh) | 5 mm |
| Default-fixture vertex clearance vs independent meridian-profile distance | 0.0034 mm observed (faceting) |
| Contact classification in reports | \|sdf\| ≤ 1e-9 m snapped to 0 |

The core SDF returns exactly `0` only when the query point lies on the
surface. Exact intersection tests use reliable float64 same-side culling,
then exact rational plane/interval predicates for every remaining pair; adjacent pairs
(sharing a vertex or edge) use exact coplanar and non-coplanar predicates;
near-coplanar adjacent pairs retain a relative `1e-12` guard for configurations
numerically indistinguishable from touching at the shared simplex.

## Guarantees vs. sampling (read this before trusting a number)

* **Collision gates are guarantees.** `body_garment_intersecting_triangles`
  and `garment_self_intersecting_triangles` are *exact* — they test whether
  any garment triangle crosses the body surface or another garment triangle,
  anywhere, independent of any sample set. A crossing between two sample
  points is still caught.
* **Clearance is a sample.** `min/p5/p50/p95/max` clearance is evaluated at a
  *declared* sample set (garment vertices + per-face centroids). A penetration
  between sample points is caught by the collision gate if the surface is
  *crossed*, but a garment that sits entirely inside the body without crossing
  its surface is caught by the clearance measurement (negative signed
  distance), not by the intersection gate. The report states which failures
  came from which mechanism, and lists the offending samples/triangle pairs
  for debugging.

## Testing and tolerance

`tests/` covers analytic positive, contact, and penetration cases against
closed-form shapes (sphere/box), tangential vertex/edge ties and a fixed box
lattice in both the single-point and batch APIs, coarse-sphere sharp-vertex
membership, the vertex-vs-collision-gate crossing case, invalid-body rejection
(including pinched vertex links, disconnected/nested/overlapping shells, and
faces crossing beyond a shared vertex), determinism of the report digest
against a frozen expected value, and GLB read-back. The v0.2.0 fast paths are
pinned by `tests/test_fast_path_equivalence.py`: frozen CPU-independent boolean
digests, live bit-for-bit comparison against the unfiltered pre-v0.2.0 BVH
nearest traversal on the host CPU, subnormal regression tests, and direct
comparison with the pure-exact rational reference. `tests/test_grade_compare.py` covers the graded
comparison library API, manifest validation, and CLI contract. Geometric tolerances are
stated explicitly above and in the tests. Image hashes are deliberately
avoided — the visual export is a vertex-coloured `.glb`, and tests read the
geometry *back* rather than hashing pixels.

## Performance

v0.2.0 adds sound floating-point fast filters (per-triangle AABB pruning,
exact shared-vertex acceptance, provable plane/box separation with subnormal
floors, and nearest-query box lower bounds) in front of the exact rational
predicates. Boolean intersection predicates match the exact rational reference
(for non-degenerate triangles) and frozen CPU-independent digests, nearest-query
outputs match the unfiltered pre-v0.2.0 BVH traversal bit-for-bit on the host
CPU, and `inspect()` tests verify exact intersection counts, gate verdicts,
analytic clearances, and same-host determinism
(`tests/test_fast_path_equivalence.py`).
Measured on CPython 3.12 / NumPy 2.x (Linux x86-64):

| Workload | v0.1.0 | v0.2.0 | Speedup |
| --- | --- | --- | --- |
| Full test suite | 304.84 s (146 tests) | 70.23 s (204 tests) | 4.34× |
| `inspect-meshes`, 8,832-face sphere + offset shell | 58.19 s | 12.11 s | 4.81× |
| `dress-and-inspect` default mannequin fixture | 18.49 s | 3.55 s | 5.20× |
| `dress-and-inspect` contact fixture (ease = 0) | 30.16 s | 4.82 s | 6.25× |

Methodology, the filter list, and the equivalence corpora:
[`docs/benchmarks.md`](docs/benchmarks.md).

## Limitations

* The default producer is a *geometric* reference dress (offset surface), not
  a cloth-physics simulation. It produces no realistic folds; folds are an
  aesthetic property of a physics producer and are out of scope for the gauge.
* The synthetic mannequin is a stylised rigid dress form, not a body scan; it
  makes no claim about soft-tissue deformation.
* Clearance is a *measurement over samples*; only the intersection gates are
  exact guarantees (see above). External `vertex_clearance` uses garment
  vertices only and does not estimate the deepest point of a surface piercing.
* External OBJ polygons must be convex because they are fan-triangulated.
  Clean GLB input is limited to one mesh on an untransformed scene-root node
  with no parent, indexed triangle primitives, finite float32 positions, and
  integer indices in one BIN buffer; sparse accessors, required/node/primitive
  extensions, external buffers, skins, morphs, and node/ancestor transforms
  are rejected rather than approximated. Every vertex must be referenced by a
  face, and output paths may not alias an input (including the region file) or
  each other. GLB export rejects zero averaged vertex normals and triangles
  collapsed by float32 quantization instead of emitting invalid geometry.
* External bodies must already be closed, connected, outward-oriented,
  non-self-intersecting 2-manifolds. The loader does not repair topology or
  invert winding. Region selectors apply to garment vertices, not body
  landmarks or anthropometric segmentations. Bodies and garments with split
  vertices at UV/normal or primitive seams must be welded by the producer
  before inspection; the loader does not weld them, and split garment seams
  can register as surface contact. Float32 GLB rounding can exceed the 1 nm contact
  tolerance, so near-contact classification should be checked against the
  original higher-precision geometry.

## Design rationale

See [`ADR.md`](ADR.md) for the architecture decision (gauge-first, not
solver-first), the normative contracts, and the verified public primary
sources.

## License

Copyright (c) 2026 Genco Divrikli.

Dual-licensed:

- **Open Source:** GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)).
- **Commercial:** A separate commercial license is available from the copyright holder for proprietary / closed-source integration without AGPL-3.0 copyleft obligations.
