<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/button-studio-header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/button-studio-header-light.svg">
    <img alt="Button Studio — Deterministic signed-distance gauge in Python and NumPy for 3D garment fitting over closed outward-oriented meshes" src="assets/button-studio-header-light.svg" width="800">
  </picture>
</div>

<p align="center">
  <a href="#status">Status</a> ·
  <a href="#what-this-baseline-provides">Baseline</a> ·
  <a href="#install">Install</a> ·
  <a href="#example">Example</a> ·
  <a href="#units-and-scale">Units</a> ·
  <a href="#tests">Tests</a> ·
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

**Pre-release.** There is no PyPI package or GitHub release yet; install from
source as shown below.

* This design branch is stacked on the measurement **baseline**
  ([PR #1](https://github.com/gencodiv/button-studio/pull/1), `release/baseline`):
  the signed-distance gauge, the fail-closed body contract, and the
  deterministic synthetic mannequin.
* The runnable **dress-and-inspect working example** — garment placement,
  clearance/contact/penetration reporting, per-region report, `.glb` export
  with a clearance colour map, and CLI — is tracked in
  [PR #2](https://github.com/gencodiv/button-studio/pull/2)
  (`release/dress-and-inspect`, pending rebase onto `release/baseline` to pick
  up the `Button Studio` package rename and profile tangent fixes).

The project was previously named DrapeGauge. The install name is now
`button-studio` and the Python import name is `button_studio`.

<p align="center">
  <img src="assets/button-studio-3d.png" alt="Three-panel 3D WebGL render from button_studio on release/baseline: watertight 2,306-vertex synthetic mannequin with height-band regions (hem, hip, waist, bust, neck), +12 mm normal-offset ease shell with SDF contour rings, and verified SignedDistanceField query vectors showing +162.66 mm ease at [0, 1.15, 0.30] and -116.47 mm interior penetration at [0, 0.90, 0.00]" width="840">
</p>

## What this baseline provides

The **measurement instrument** and its contract:

* `SignedDistanceField` — signed distance over a closed, outward-oriented body
  mesh. The magnitude is the exact point-to-triangle distance; the sign is the
  primary outward-normal test, checked against a winding-number membership
  fallback (summed triangle solid angles) at ambiguous points. Membership is
  authoritative for a valid closed body: at sharp vertices and tangential
  ties the returned sign is the membership sign, and any disagreement with
  the local normal test is flagged (`ambiguous`), never silently averaged —
  in both the single-point and batch APIs. Zero is reserved for genuine
  contact.
* `validate_body` / `validate_garment` — fail-closed geometry validation:
  non-finite, degenerate, non-manifold (edges or vertex links), open,
  inverted, disconnected (disjoint, nested, or overlapping shells), pinched
  (shells touching at one vertex), and self-intersecting bodies are refused,
  never "repaired". The body contract is a single edge-connected, closed,
  outward-oriented 2-manifold in metres; validation is scale-invariant (see
  `ADR.md`, "Component and vertex-link contract" and "Scale and degeneracy
  contract").
* `make_mannequin` — a deterministic synthetic dress form (a surface of
  revolution, closed and outward-oriented by construction, region-labelled by
  height band).
* `Mesh` — the `float64` triangle-mesh container (metres, `y up, +z front`)
  with a SHA-256 content hash used to pin fixtures.
* Exact triangle–triangle intersection (Möller 1997) and a deterministic
  bounding-volume hierarchy (nearest-triangle and ray queries).

## Install

Requires Python ≥ 3.9 and `numpy` ≥ 1.22. CI runs the suite on Python 3.11
and 3.12.

From a checkout of this branch:

```bash
python -m venv .venv && . .venv/bin/activate
pip install .
```

For a clean development install (editable, with test dependencies):

```bash
pip install -e '.[test]'
pytest -q
```

## Example

```python
from button_studio import SignedDistanceField, make_mannequin, validate_body

body = make_mannequin()
validate_body(body)                 # raises ValidationError on any contract violation
sdf = SignedDistanceField(body)

# A point at bust height, 300 mm out along +z (the surface there is ~137 mm
# out), so the garment-side point floats ~163 mm clear of the body:
r = sdf.signed_distance([0.0, 1.15, 0.30])
print(r.distance)                   # +0.16266... (ease, in metres)

# A point on the axis inside the body is penetration:
print(sdf.signed_distance([0.0, 0.9, 0.0]).distance)
                                    # -0.11647... (penetration, in metres)
```

The positive distance agrees with an independent Catmull-Rom evaluation of the
published radius profile (`src/button_studio/body.py`) to within 0.001 mm; the
residual is mesh discretisation. Distances are always measured against the
actual mesh, not the smooth profile.

## Units and scale

One convention, no silent conversions (see [`ADR.md`](ADR.md), "Units"):

| Quantity | Unit |
| --- | --- |
| 3D geometry, signed distances | metres (`y up, +z front`) |
| pattern/edge length, clearance, reports | millimetres |
| body landmark *input* | centimetres (EN 13402-3) |

## Tolerances

Distances are measured against the **faceted mesh**, not a smooth profile.
The tolerances used and verified by the suite:

| Comparison | Tolerance |
| --- | --- |
| Box queries vs closed-form `box_sdf` (incl. face/edge/corner ties and contact) | 1e-12 m |
| Mannequin ring radii vs independent Catmull-Rom evaluation of the control table | 1e-12 m |
| Neck SDF queries vs independent capped-profile meridian minimum (48×48 mesh) | 2 mm (ring/chord discretisation) |
| README example vs independent profile evaluation at bust height | 0.001 mm |
| Sphere mesh vs analytic `sphere_sdf` (128×64 mesh) | 5 mm |
| Contact classification in pipeline reports (PR #2) | \|sdf\| ≤ 1e-9 m snapped to 0 |

The core SDF returns exactly `0` only when the query point lies on the
surface. Exact intersection tests run in float64 with no epsilon for
non-adjacent pairs; adjacent pairs (sharing a vertex or edge) use relative
`1e-12` coplanarity/transversality guards — below that, configurations are
numerically indistinguishable from touching at the shared simplex.

## Guarantees vs. sampling

The signed distance is a *measurement* at a query point: the magnitude is the
exact Euclidean distance to the closest surface point, and the sign is the
primary normal test checked against winding-number membership at ambiguous
points. Exact triangle–triangle intersection — a *guarantee* over the whole
surface, independent of any sample set — is part of the dress-and-inspect
pipeline's acceptance gates (PR #2), not this core module.

## Tests

```bash
pytest -q
```

The suite checks the gauge against analytic sphere and box bodies with
closed-form signed distances (positive, contact, and negative cases, including
tangential vertex/edge ties that must not collapse to zero), a fixed box
lattice and coarse-sphere lattice in both the single-point and batch APIs,
verifies every mannequin ring against an independent evaluation of the
published radius profile, exercises the exact intersection test and BVH, and
asserts fail-closed rejection of invalid bodies: non-finite coordinates,
degenerate triangles, non-manifold edges, non-manifold vertex links (shells
touching at a vertex), open meshes, inverted orientation, disconnected shells
(including nested and overlapping ones), and self-intersection — including
faces that cross beyond a shared vertex. Valid controls (mannequin, spheres,
boxes, convex bipyramid, embedded torus, coplanar face neighbours) must pass.

## Design rationale

See [`ADR.md`](ADR.md) for the architecture decision (gauge-first, not
solver-first), the normative definitions, and the verified public primary
sources.

## License

MIT — see [`LICENSE`](LICENSE).
