# DrapeGauge

A deterministic signed-distance gauge for 3D garment fitting.

DrapeGauge answers one question reproducibly: **does a given garment fit a
given body, and by how much?** "Fit" is a pure geometry measurement — the
*signed distance* from a closed body surface to a garment surface:

* `sdf > 0` → **ease** (the garment floats over the body),
* `sdf = 0` → **contact** (the garment touches the body),
* `sdf < 0` → **penetration** (the garment sinks into the body).

It is computed in-process with `numpy`, with no GPU, no cloth solver, and no
fabric parameters. The measurement is deterministic: the same inputs produce
the same numbers on any machine.

See [`ADR.md`](ADR.md) for the design rationale and the public primary sources.

## What it ships

A real, runnable **dress-and-inspect** pipeline:

1. **Resolve body** — a synthetic, deterministic dress-form mannequin (a
   surface of revolution, closed and outward-oriented by construction), or an
   analytic sphere/box for tests. Bodies are validated *fail-closed*: an open,
   non-manifold, degenerate, inverted, or non-finite body is refused, never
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
     intersection, float64, no epsilon).
   * **Sampled measurements**: signed clearance at garment vertices **plus**
     per-face barycentric samples, reported as `min/p5/p50/p95/max` and
     region-masked.
5. **Export** — a binary glTF 2.0 (`.glb`) with a `COLOR_0` clearance map
   (blue = ease, white = contact, red = penetration) on the garment, plus a
   machine- and human-readable `report.json` with a deterministic digest.
6. **Assert** — a reproducibility contract (the digest is stable across runs
   and platforms).

## Install

Requires Python ≥ 3.9 and `numpy`.

```bash
python -m venv .venv && . .venv/bin/activate
pip install .
drapegauge --version
```

For development:

```bash
pip install -e '.[test]'
pytest
```

## Quick start

```bash
# Default dress-and-inspect (12 mm ease over the mannequin's hip→bust band):
drapegauge dress-and-inspect --out out
```

This writes `out/report.json` and `out/dress.glb` and prints a summary:

```
verdict: PASS
clearance (mm): min=11.9712 p5=11.9724 p50=11.9747 p95=12.0000 max=12.0000
region clearance (mm):
  hem      ...
digest: 376c8d8f044f314d08835373cfb4a09f942a8d49aba71fb7da0e1a134b8d0bcc
outputs: out/report.json, out/dress.glb
```

Open `out/dress.glb` in any glTF viewer (e.g. <https://gltf-viewer.donmccurdy.com>)
to see the colour-coded clearance.

A **contact** placement (zero ease) and a **penetrating** placement (negative
ease) are one flag away:

```bash
drapegauge dress-and-inspect --ease-mm 0    --out out-contact
drapegauge dress-and-inspect --ease-mm -5   --out out-penetrate
```

> Contact (`ease = 0`) is a boundary state: the clearance measurement reports
> `0`, but the exact intersection gate flags the coincident surfaces — by
> design, a "fit" requires strictly positive ease. A penetrating placement
> fails the `min_clearance` gate.

## Python API

```python
from drapegauge import make_mannequin, GarmentSpec, InspectConfig, dress_and_inspect

out = dress_and_inspect("out", body=make_mannequin(),
                        spec=GarmentSpec(ease_mm=12.0),
                        config=InspectConfig(face_sample_scheme="centroid"))
print(out.result.percentiles_mm())
print(out.result.region_report())
print(out.result.classification_counts())
```

## CLI reference

```
drapegauge dress-and-inspect [--out DIR] [--ease-mm MM]
                             [--y-min-mm MM] [--y-max-mm MM]
                             [--face-samples {centroid,none}] [--body mannequin]

drapegauge validate-body <mesh.json>
```

`validate-body` reads a minimal JSON mesh `{"vertices": [[x,y,z],...],
"faces": [[i,j,k],...]}` (metres, `y up, +z front`) and reports pass/fail with
the exact reason — this is the public interface for exercising invalid-body
rejection.

## Units and scale

One convention, no silent conversions (see `ADR.md` § "Units"):

| Quantity | Unit |
| --- | --- |
| 3D geometry, signed distances | metres (`y up, +z front`) |
| pattern/edge length, clearance, reports | millimetres |
| body landmark *input* | centimetres (EN 13402-3) |

Every stored value carries its unit in `report.json`; conversion happens
exactly once, at the boundary.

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
closed-form shapes (sphere/box), the vertex-vs-collision-gate crossing case,
invalid-body rejection, determinism of the report digest, and GLB read-back.
Geometric tolerance is stated explicitly: the mesh-based signed distance is
compared against the analytic closed form within a documented tolerance
(`REPORT_TOLERANCE_MM`). Image hashes are deliberately avoided — the visual
export is a vertex-coloured `.glb`, and tests read the geometry *back* rather
than hashing pixels.

## Limitations

* The default producer is a *geometric* reference dress (offset surface), not
  a cloth-physics simulation. It produces no realistic folds; folds are an
  aesthetic property of a physics producer and are out of scope for the gauge.
* The synthetic mannequin is a stylised rigid dress form, not a body scan; it
  makes no claim about soft-tissue deformation.
* Clearance is a *measurement over samples*; only the intersection gates are
  exact guarantees (see above).

## License

MIT — see [`LICENSE`](LICENSE).
