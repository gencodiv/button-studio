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
  <a href="#units-and-scale">Units</a> ·
  <a href="#testing-and-tolerance">Tests</a> ·
  <a href="ADR.md">ADR</a>
</p>

Fit and inspect synthetic 3D garments with a deterministic signed-distance
gauge.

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

The Python library measures signed distance from a synthetic mannequin. The CLI inspects a garment and exports a clearance report and a colour-coded GLB.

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
     intersection, float64; adjacent pairs are tested for intersection
     *beyond* their shared vertex/edge, not exempted).
   * **Sampled measurements**: signed clearance at garment vertices **plus**
     per-face centroids, reported as `min/p5/p50/p95/max` and region-masked.
     The sign is the primary normal test checked against winding-number
     membership; membership is authoritative, and disagreements are reported
     as `sign_disagreement_samples`.
5. **Export** — a binary glTF 2.0 (`.glb`) with a `COLOR_0` clearance map
   (blue = ease, white = contact, red = penetration) on the garment, plus a
   machine- and human-readable `report.json` with a deterministic digest.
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
surface. Exact intersection tests run in float64 with no epsilon for
non-adjacent pairs; adjacent pairs (sharing a vertex or edge) use relative
`1e-12` coplanarity/transversality guards — below that, configurations are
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
against a frozen expected value, and GLB read-back. Geometric tolerances are
stated explicitly above and in the tests. Image hashes are deliberately
avoided — the visual export is a vertex-coloured `.glb`, and tests read the
geometry *back* rather than hashing pixels.

## Limitations

* The default producer is a *geometric* reference dress (offset surface), not
  a cloth-physics simulation. It produces no realistic folds; folds are an
  aesthetic property of a physics producer and are out of scope for the gauge.
* The synthetic mannequin is a stylised rigid dress form, not a body scan; it
  makes no claim about soft-tissue deformation.
* Clearance is a *measurement over samples*; only the intersection gates are
  exact guarantees (see above).

## Design rationale

See [`ADR.md`](ADR.md) for the architecture decision (gauge-first, not
solver-first), the normative contracts, and the verified public primary
sources.

## License

Copyright (c) 2026 Genco Divrikli.

Dual-licensed:

- **Open Source:** GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)).
- **Commercial:** A separate commercial license is available from the copyright holder for proprietary / closed-source integration without AGPL-3.0 copyleft obligations.
