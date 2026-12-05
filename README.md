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

## What this provides

The **measurement instrument** and its contract:

* `SignedDistanceField` — signed distance over a closed, outward-oriented body
  mesh, with the primary normal test and a ray-parity fallback that must agree
  (a disagreement is surfaced, never silently averaged).
* `validate_body` / `validate_garment` — fail-closed geometry validation:
  non-finite, degenerate, non-manifold, open, and inverted meshes are refused,
  never "repaired".
* `make_mannequin` — a deterministic synthetic dress form (a surface of
  revolution, closed and outward-oriented by construction, region-labelled by
  height band).
* `Mesh` — the numpy triangle-mesh container (metres, `y up, +z front`) with a
  content hash used to pin fixtures.

The **dress-and-inspect pipeline** (garment placement, clearance/contact/
penetration reporting, region report, `.glb` export) is layered on top of this
core.

## Install

Requires Python ≥ 3.9 and `numpy`.

```bash
python -m venv .venv && . .venv/bin/activate
pip install .
```

For development:

```bash
pip install -e '.[test]'
pytest
```

## Example

```python
from drapegauge import SignedDistanceField, make_mannequin, validate_body

body = make_mannequin()
validate_body(body)                 # raises on any contract violation
sdf = SignedDistanceField(body)

# A point 50 mm in front of the bust (outward) is ease:
r = sdf.signed_distance([0.0, 1.15, 0.30])
print(r.distance)  # > 0 (metres)

# A point inside the body is penetration:
print(sdf.signed_distance([0.0, 0.9, 0.0]).distance)  # < 0
```

## Units and scale

One convention, no silent conversions (see `ADR.md` § "Units"):

| Quantity | Unit |
| --- | --- |
| 3D geometry, signed distances | metres (`y up, +z front`) |
| pattern/edge length, clearance, reports | millimetres |
| body landmark *input* | centimetres (EN 13402-3) |

## Guarantees vs. sampling

The signed distance is a *measurement* at a query point. The magnitude is the
exact Euclidean distance to the closest surface point; the sign is the
primary normal test, verified by ray parity at ambiguous points. Exact
triangle-triangle intersection (a *guarantee* over the whole surface) is part
of the pipeline's acceptance gates, not this core module.

## License

MIT — see [`LICENSE`](LICENSE).
