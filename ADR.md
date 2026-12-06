# ADR-001 — A deterministic signed-distance gauge is the source of truth for 3D garment fitting

- **Status:** Accepted
- **Date:** 2026-12-05
- **Scope:** Button Studio — an English-language, open-source 3D garment-fitting
  measurement tool. This record fixes the fitting/clearance architecture and
  its definitions, and the public primary sources that informed them.

---

## 1. Context

Button Studio must answer one question reproducibly: **does a given garment fit
a given body, and by how much?** "Fit" here means *clearance* (the garment
floats over the body, i.e. ease) and *penetration* (the garment sinks into the
body). It is a *measurement* problem, not a cloth-simulation problem.

Two findings from the public literature force a decision.

**Fit numbers must not inherit cloth-solver error.** Published drape-validation
studies calibrate *relative* drape shape against a physical test — the Cusick
drape meter — rather than claiming absolute fit/clearance from a solver:

* Feng, Huang, Xu & Wang (2022) estimate *bending stiffness* parameters by
  matching multi-view Cusick drape depth images against a simulator, over 618
  real fabrics. The paper is explicit that numerical error in simulation is
  "persistent", and the output is a *parameter estimate*, not an absolute
  clearance.
* Ju et al. (2024) estimate stretching and bending parameters from a
  tag-information + Cusick-silhouette cascade, validated on ~5,000 fabrics.
  They cite the cloth model as grounded in Baraff & Witkin's mass-spring
  formulation, and report results as *parameter* accuracy (R²/RMSE), not as
  absolute fit.
* Petrak et al. (2021) show that even the *polygonal mesh density* of the
  simulated surface changes the measured drape coefficient — the number you
  read off a simulation depends on discretisation, not only on fabric.

The common thread: solvers are validated for *relative* drape on calibrated
fabrics, and their numeric output is bounded by parameter and mesh accuracy.
Button Studio therefore does not derive fit from a solver.

**Fit/clearance is a pure geometry measurement.** Whether a mesh floats or
penetrates a body is a signed-distance question. A closed, outward-oriented
body surface defines a signed field: outside is positive, inside is negative.
This can be computed deterministically in-process with no GPU, no dynamics,
and no fabric parameters. Prior art uses distance fields for garments
explicitly — DrapeNet (De Luigi et al., CVPR 2023) models garments as
unsigned distance fields — but Button Studio needs a *signed* field against a
closed body, which is what distinguishes ease from penetration.

## 2. Decision drivers

1. **Reproducibility first.** Same inputs → same bytes, any machine, no GPU,
   no wall-clock dependence.
2. **Independence.** The measuring instrument never trusts the producer: it
   reads vertex positions and topology and recomputes every number.
3. **Signed, not unsigned.** Clearance must distinguish ease from penetration.
4. **Honest fidelity labels.** Folds/wrinkles are an aesthetic property of a
   physics producer, not the gauge's claim; fit/clearance is.
5. **Visualizable.** Every result is inspectable without special tooling — a
   `.glb` with a signed clearance colour map.

## 3. Options considered

### Option A — Solver-first (cloth-physics producer is the source of truth)

Drape with a cloth solver, then derive fit from the produced final frame.

* **Pros.** Realistic folds and wrinkles.
* **Cons.** Non-deterministic in practice (GPU float non-associativity, solver
  iteration counts, host scheduling). Adds an interpreter and GPU host. Fabric
  parameters are unitless/effective knobs, not measurements, so absolute fit
  numbers inherit model error that no public source validates. The least
  trustworthy, most expensive part of the stack decides the fit number.

### Option B — Gauge-first (deterministic in-process signed distance is the
source of truth)

Fit/clearance/ease are measured directly as signed distance between a
contract-conforming body mesh and a garment mesh, computed in-process with
numpy. The dressed mesh comes from a deterministic geometric dress
(offset-surface placement). An external physics solver is an **optional
producer** whose output must pass the same gauge before any of its numbers are
quoted.

* **Pros.** Fully deterministic. numpy only, no GPU, no interpreter. Fit
  numbers independent of any solver. Unit-testable and CI-able.
* **Cons.** No realistic folds (delegated to Option A when a fold *visual* is
  wanted, but its fit numbers are still re-measured by the gauge).

### Comparison

| Criterion | A — solver-first | B — gauge-first |
| --- | --- | --- |
| Reproducibility (same input → same bytes) | Not guaranteed | **Guaranteed** |
| Fit independent of solver error | No | **Yes** |
| Signed ease vs penetration | No | **Yes** |
| Runtime dependency surface | Interpreter + GPU | **numpy only** |
| Unit-testable | Weak | **Strong** |
| Realistic folds | **Yes** | No (optional producer) |
| Fabric-measurement honesty | Inherits effective params | **Not needed for fit** |

## 4. Decision

**Adopt Option B (gauge-first).** The signed-distance gauge is the single
source of truth for fit, clearance, ease, and penetration. A physics producer
is retained only as an optional drape *producer*; anything it emits is
accepted only after the independent gauge passes it.

## 5. Normative definitions

### 5.1 Synthetic body mesh

A **single connected**, closed (watertight) triangular 2-manifold
`body = {V, F, region}` without self-intersections, with:

* `V` in **metres**, axes `y up, +z front` (glTF-native).
* `F` triangles with a **consistent outward orientation**.
* `region` a per-vertex index into a fixed set of height bands
  (`hem, hip, waist, bust, neck`) so clearance is reported per region.

The gauge accepts a body only if it satisfies the contract and is
hash-bound (referenced by the SHA-256 of its geometry bytes).

**Component and vertex-link contract.** Faces must be edge-connected into a
single component, and the link of every vertex (the polygon of edges opposite
it in its incident faces) must be a single cycle. Disconnected components —
disjoint, nested, or overlapping shells — and pinched vertices (shells
touching at one vertex, whose link is two disjoint cycles) are refused. The
sign tests assume one outward-oriented volume: an inward or nested component
breaks them even when the aggregate signed volume is positive. With one
connected component, the aggregate outward-volume check is exactly the
per-component orientation check. Signed volume is evaluated about the first
vertex rather than the global origin, avoiding translation-induced
cancellation for coordinates far from the origin.

**Scale and degeneracy contract.** Coordinates are metres; validation is
scale-invariant (no rescaling, no absolute size bound). The exact
intersection tests use relative guards: the segment–triangle determinant
scales as the cube of the mesh scale, so an absolute guard would silently
disable self-intersection detection on small meshes. A triangle is
degenerate if its area-normal is zero, or at or below `1e-30` m² — the
absolute floor tied to the ray/triangle utility's determinant guard. Such
triangles are refused at validation time rather than silently corrupting
later measurements.

### 5.2 Synthetic garment mesh

An **open** triangular mesh (cut at hems/cuffs/neck). The garment is never
required to be watertight, and is never the reference surface for a signed
field.

### 5.3 "Fitting" — two senses, kept separate

1. **Body fitting** = choosing the body's anthropometry. In Button Studio the
   body is a deterministic synthetic fixture; it is not a per-run optimisation.
2. **Garment fitting** = the *measurement* of how the dressed garment relates
   to the body: clearance, ease, contact, penetration. This is the gauge's
   output and the only meaning of "fit number".

### 5.4 Clearance and ease

* **Clearance** = signed distance from the body surface to the garment
  surface, evaluated at garment surface samples. Positive = ease; negative =
  penetration.
* Reporting is a distribution over garment samples, **region-masked**, and
  includes `min, p5, p50, p95, max` — never only the minimum.

### 5.5 Signed-distance assumptions

1. **Reference surface.** The body is the reference; the garment is only ever
   a query set of points.
2. **Magnitude.** `|sdf(p)| = min_{q ∈ body} ‖p − q‖`, computed as
   point-to-triangle closest distance (exact at vertices *and* across faces).
3. **Sign convention.** `sdf < 0` ⇔ inside; `sdf = 0` ⇔ on the surface;
   `sdf > 0` ⇔ outside. **Primary sign test:** for a closed, consistently
   outward-oriented body, `sign = sign( dot(p − q, n(q)) )` where `q` is the
   closest surface point and `n(q)` its outward normal. **Fallback
   verification:** a winding-number membership test (sum of signed solid
   angles of all body triangles; ±4π inside, 0 outside) checks the sign at
   ambiguous points (closest point on an edge/vertex, where a single face
   normal is not authoritative). Unlike ray-crossing parity it is continuous
   across shared edges and vertices — no boundary counting rules that
   double-count or miss shared-edge hits, no majority vote that symmetric
   queries can defeat. **Authoritative sign:** for a valid closed body,
   membership wins: when the fallback disagrees with the primary test
   (possible at sharp vertices where several faces tie as closest), the
   returned distance carries the membership sign and the disagreement is
   flagged (`ambiguous`) as a diagnostic — surfaced, never silently
   averaged, in both the single-point and batch APIs. When the primary test
   is *inconclusive* at a non-zero distance (`dot == 0`, e.g. the offset is
   tangent to the returned face at a vertex/edge tie), the fallback decides
   the sign; zero is reserved for genuine contact, so a positive true
   distance is never reported as zero. With the fallback disabled
   (`fallback="never"`), an inconclusive primary test is flagged ambiguous
   rather than reported as contact, and sharp-vertex ties can carry the
   wrong sign.
4. **Garment samples.** Clearance is evaluated at garment vertices **plus** a
   fixed per-face barycentric sample, so it is measured across faces, not only
   at vertices.
5. **Degenerate input.** A degenerate body triangle makes the body invalid for
   SDF; the gauge never interpolates through a degenerate element.

### 5.6 Units

One convention, no silent conversions — 3D geometry and signed distances in
metres; pattern/edge length and clearance reports in millimetres; body
landmark input in centimetres. Every stored value carries its unit; conversion
happens exactly once, at the boundary.

### 5.7 Invalid geometry (fail-closed)

Refused (never repaired silently): non-finite coordinates; degenerate
triangles (zero area, or at or below the intersection guard); non-manifold
edges (an edge shared by more than two faces); non-manifold vertex links
(pinched vertices); inconsistent orientation; an open body; a disconnected
body (disjoint, nested, or overlapping shells); a self-intersecting body
(exact triangle–triangle test; pairs sharing a vertex or edge are tested for
intersection *beyond* the shared simplex, not exempted); a garment–body
intersection; a garment self-intersection; garment vertices outside the body
AABB grown by a fixed margin.

## 6. Acceptance gates (versioned)

The acceptance is a frozen, versioned gate set (`button-studio-gates/v1`):

1. `body_garment_intersecting_triangles == 0` — exact triangle-triangle
   intersection (Möller 1997, float64 with exact rational plane/interval
   fallback for numerically unreliable predicates), candidate search by an
   independent bounding-volume hierarchy.
2. `garment_self_intersecting_triangles == 0` — pairs sharing a vertex or
   edge are tested for intersection beyond the shared simplex (coplanar
   overlap area; edge piercings for vertex-sharing pairs), not exempted.
3. `min_clearance_mm >= 0` — no garment sample may have `sdf < 0`.
4. `non_finite_coordinates == 0`.
5. `vertices_outside_body_box == 0` — body AABB grown by 0.5 m.

Gates 1–2 are **exact guarantees**; gate 3 is a **sampled measurement** (see
§7). Numbers may never be loosened; a change is a new version plus an
independent review.

## 7. Sampling vs. collision guarantees

This distinction is load-bearing and is surfaced in every report:

* **Collision gates (guarantees).** Triangle-triangle intersection is exact —
  it holds for the *whole* surface, not for a finite sample set. A garment
  triangle that crosses the body surface is caught even if the crossing lies
  strictly between garment vertices.
* **Clearance (sampling).** The signed-distance distribution is evaluated at a
  *declared* sample set. A garment that sits entirely inside the body without
  crossing its surface is caught by the clearance measurement (negative signed
  distance), not by the intersection gate; a crossing between sample points is
  caught by the intersection gate. Both mechanisms are reported separately,
  with the offending samples/triangle pairs listed.

The `tests/` suite makes this concrete: a triangle whose three vertices are all
outside a sphere but whose interior crosses it is caught by the collision gate
even with vertex-only sampling, and by the clearance measurement once a
face-interior sample is enabled.

## 8. Consequences

* **Positive.** Fit/clearance/ease become deterministic, signed, unit-testable
  measurements, independent of solver fidelity. CI can assert exact numbers.
* **Negative.** The default path produces no realistic folds, and the
  geometric dress is a stylised reference that must be labelled as such.
* **Risks.** SDF sign near creases (mitigated by the ray-parity fallback);
  offset-surface clearance profiles differing from a real garment (mitigated
  by labelling it a *reference* fit); rigid-mannequin vs. soft-tissue error
  (out of scope, stated wherever fit numbers are quoted).

## 9. References (verified public primary sources)

* Baraff, D., Witkin, A. — "Large Steps in Cloth Simulation", *Proceedings of
  SIGGRAPH '98*, pp. 43–54. DOI [10.1145/280814.280821](https://doi.org/10.1145/280814.280821).
  Canonical implicit-integration mass-spring cloth model; cited as the
  cloth-model ground in the parameter-estimation literature.
* De Luigi, L., Li, R., Guillard, B., Salzmann, M., Fua, P. — "DrapeNet:
  Garment Generation and Self-Supervised Draping", *CVPR 2023*, pp. 1451–1460.
  arXiv [2211.11277](https://arxiv.org/abs/2211.11277). Precedent for
  representing garments as (unsigned) distance fields; Button Studio uses a
  *signed* field against a closed body instead.
* Ericson, C. — *Real-Time Collision Detection*, Morgan Kaufmann, 2004.
  Source of the point-to-triangle closest-point method and bounding-volume
  hierarchies used in the checker.
* Feng, X., Huang, W., Xu, W., Wang, H. — "Learning-Based Bending Stiffness
  Parameter Estimation by a Drape Tester", *ACM Transactions on Graphics*
  41(6), Article 1. DOI [10.1145/3550454.3555464](https://doi.org/10.1145/3550454.3555464).
  Simulation-in-the-loop bending-stiffness estimation from Cusick drape depth
  images over 618 fabrics; cited for the position that solver output is a
  *parameter estimate*, not an absolute clearance.
* Ju, E., Kim, K., Yoon, S., Shim, E., Kang, G.-C., Chang, P. S., Choi, M. G.
  — "Estimating Cloth Simulation Parameters From Tag Information and Cusick
  Drape Test", *Computer Graphics Forum* 43(2). DOI
  [10.1111/cgf.15027](https://doi.org/10.1111/cgf.15027). Cascaded
  stretching/bending estimation from tag information + Cusick silhouette;
  cited for the same position.
* Möller, T. — "A Fast Triangle-Triangle Intersection Test", *Journal of
  Graphics Tools* 2(2):25–30. DOI
  [10.1080/10867651.1997.10487472](https://doi.org/10.1080/10867651.1997.10487472).
  The exact intersection test used by gates 1–2.
* Möller, T., Trumbore, B. — "Fast, Minimum Storage Ray/Triangle
  Intersection", *Journal of Graphics Tools* 2(1):21–28, 1997. Used by the
  ray-parity fallback.
* Petrak, S., Mahnić Naglić, M., Rogale, D., Geršak, J. — "Analysis of
  Polygonal Computer Model Parameters and Influence on Fabric Drape
  Simulation", *Materials* 14(21):6259. DOI
  [10.3390/ma14216259](https://doi.org/10.3390/ma14216259). Mesh density of
  the simulated surface changes the measured drape coefficient; cited for the
  position that simulation output is discretisation-dependent.
* EN 13402-3:2017 — *Size designation of clothes — Part 3: Size labelling
  based on body measurements and intervals.* Source of the centimetre-based
  primary/secondary body-dimension convention.
* ISO 9073-9:2008 — *Textiles — Test methods for nonwovens — Part 9:
  Determination of drape coefficient.* The standardised drape-coefficient
  target used by the calibration literature above.
* Van Oosterom, A., Strackee, J. — "The Solid Angle of a Plane Triangle",
  *IEEE Transactions on Biomedical Engineering* BME-30(2):125–126, 1983.
  DOI [10.1109/TBME.1983.325242](https://doi.org/10.1109/TBME.1983.325242).
  The closed-form triangle solid angle summed by the winding-number
  membership fallback; its continuity across shared edges/vertices is what
  makes the sign robust where ray-crossing parity double-counts or misses.
* Jacobson, A., Kavan, L., Sorkine-Hornung, O. — "Robust Inside-Out
  Segmentation using Generalized Winding Numbers", *ACM Transactions on
  Graphics* 32(4) (SIGGRAPH 2013). DOI
  [10.1145/2461912.2461916](https://doi.org/10.1145/2461912.2461916).
  Precedent for the winding number as a robust inside/outside membership
  test; here it is authoritative over the local normal test at ambiguous
  closest points.

---

# ADR-002 — External meshes cross one explicit coordinate boundary and retain two independent penetration signals

- **Status:** Accepted
- **Date:** 2026-12-06
- **Scope:** `inspect-meshes`, external OBJ/clean-GLB loading, region summaries,
  and numerical GLB extras. ADR-001 and the existing dress-and-inspect report
  schema remain unchanged.

## 1. Context and outcome

The operator needs to measure an existing body/garment pair without building a
synthetic mannequin. The acceptance condition is a reproducible CLI run that
normalizes explicit input units and axes, reports vertex clearance separately
from whole-triangle surface intersections, and attributes both signals to
caller-defined garment regions. A triangle must still be reported when its
interior crosses the body while all three vertices have positive clearance.

The affected entry point is `button-studio inspect-meshes`. `external_io` owns
parsing, normalization, and region selection; `external` owns the external
report; the existing `inspect`, SDF, geometry, and GLB modules remain the
measurement and export authorities. No dependency is added.

## 2. Coordinate normalization options

### Option A — Normalize in place and repair orientation when needed

Scale vertices, swap or negate axes according to the requested convention, and
reverse faces if the resulting body volume is negative.

* **Pros.** Accepts a broader range of accidentally inverted inputs.
* **Cons.** A reflection or silent face reversal changes the producer's data
  and can conceal a frame mistake. Sign preservation becomes difficult to
  audit, violating the fail-closed body contract.

### Option B — One explicit positive-determinant rigid rotation and positive scale

Require `--unit {m,cm,mm}` and `--up-axis {y,z}`. Apply the scale exactly once.
For Z-up input use `(x, y, z) -> (x, z, -y)`; for Y-up input use identity. Keep
the face index order unchanged. The rotation matrix has determinant exactly
`+1` and is recorded in the report.

* **Pros.** Distances in equivalent unit/frame representations are identical;
  winding and outward orientation are preserved by construction; no repair is
  hidden from the caller.
* **Cons.** Inverted bodies and files with undocumented conventions are
  rejected rather than repaired.

**Decision:** Option B. Non-finite values are rejected before and after
normalization. A non-outward body remains invalid; the loader never reverses
its faces.

## 3. Penetration reporting options

### Option A — Increase SDF sampling until vertex and surface results agree

Sample face centroids or denser barycentric grids and infer surface penetration
from negative samples.

* **Pros.** One reporting mechanism and straightforward region assignment.
* **Cons.** No finite sample set proves absence of a crossing. A piercing
  triangle with three positive vertices can still be missed, and denser
  sampling changes the meaning of the percentiles.

### Option B — Report vertex SDF statistics and exact surface intersections independently

Use vertex-only SDF sampling for `vertex_clearance`, including `min_mm`,
`median_mm`, `p05_mm`, `p95_mm`, and penetration counts. Independently run the
existing exact triangle–triangle test for `surface_intersections` and list the
body/garment face pairs. Keep both fields in every region summary.

* **Pros.** The positive-vertex/interior-piercing case is explicit; sampled
  statistics do not acquire an unintended collision-guarantee meaning; the
  existing verified intersection implementation is reused.
* **Cons.** The two counts can legitimately disagree and require documentation.
  Vertex clearance alone does not measure the deepest interior penetration.

**Decision:** Option B. Region percentiles use only member garment vertices and
NumPy's linear percentile interpolation. A region's
`surface_intersection_count` is the number of intersecting garment triangles
with at least one member vertex, not the number of body/garment pairs. Regions
may overlap or leave vertices unassigned; each region is an independent
selector, not a partition.

## 4. Region and GLB data ownership

Region JSON selects garment vertices by exactly one of:

* `vertex_indices`: zero-based indices into the loaded garment;
* `y_band_m`: inclusive `[minimum, maximum]` canonical Y coordinates;
* `bounds_m`: inclusive canonical `[[min_x,min_y,min_z],
  [max_x,max_y,max_z]]` corners.

Region coordinates always use normalized metres and Y-up, regardless of input
unit or axis. Duplicate names, duplicate explicit indices, malformed bounds,
and out-of-range indices are validation errors. Empty selections are retained
with null distance statistics rather than fabricated zeroes.

The colour ramp remains a visual aid and saturates at ±20 mm. The garment GLB
mesh's `extras.button_studio` stores full-precision numerical vertex clearance
in millimetres, penetrating indices, region definitions, member indices, and
region summaries. Consumers must read those extras for numerical or regional
analysis, never invert the colour ramp.

## 5. External format boundary and failure modes

OBJ supports position records and polygon faces, including negative position
indices; polygons are fan-triangulated in source order. Clean GLB supports one
mesh referenced by one untransformed scene-root node with no parent, indexed
triangle primitives, float32 positions, and integer indices in one binary
buffer. Primitives may share a `POSITION` accessor without duplicating its
vertices, but every primitive's indices are bounded by that accessor. Sparse
accessors, required/node/primitive extensions, external buffers, skins, morph
targets/weights, and node/ancestor transforms are rejected. Every input vertex
must be referenced by a face: stray vertices are rejected rather than dropped,
so region indices cannot shift and unused coordinates cannot widen the body
box or enter percentiles. These restrictions avoid silently applying an
incomplete scene transform, deformation, or extension implementation.

Both formats reject malformed indices, empty meshes, non-finite vertices, and
degenerate faces. Bodies additionally pass the complete ADR-001 closed,
connected, outward-oriented, non-self-intersecting manifold validation.
Garments may be open but may not have edges shared by more than two faces.
Unknown units/axes and unsupported extensions fail before measurement. Output
paths that alias an input or each other (including symlinks and hard links) are
rejected before writing (with symlinks resolved before `..` normalization).
GLB export rejects positions outside finite float32 range and triangles that
become degenerate after float32 quantization; its JSON serializer rejects
non-finite numbers, and zero/cancelled
vertex normals are refused rather than written as invalid glTF unit vectors.
Region bounds accept JSON numbers only, never booleans or numeric strings.
MM/CM conversion uses decimal-equivalent division so inclusive region bounds
match their metre representations. Float64 arithmetic overflow during
inspection is surfaced as a typed validation error. A penetrating or
intersecting garment still produces its report/GLB and exits non-zero; invalid
input produces no inspection result.

## 6. Invariants and verification

1. Unit scaling is positive, the axis rotation determinant is exactly `+1`,
   and face winding is unchanged.
2. Equivalent MM/Z-up and M/Y-up inputs yield the same canonical vertices and
   signed distances within float64 conversion tolerance.
3. `vertex_clearance` describes vertices only; `surface_intersections`
   describes exact whole-surface triangle pairs only.
4. Region statistics are deterministic functions of canonical garment vertex
   indices and the declared selectors.
5. GLB numerical extras, not saturated colours, are authoritative on read-back.
6. Existing report schema and frozen dress-and-inspect digest are unchanged.

The analytical suite checks equivalent unit/frame conversion, OBJ and clean
GLB equivalence, shared-accessor topology, ancestor-transform rejection,
malformed buffer references, a shallow-angle coplanar crossing, a box-piercing
triangle whose three vertices are each +1 mm outside, hand-calculated region
percentiles, GLB extras above the colour saturation limit,
open/non-finite/degenerate geometry, unknown units, out-of-range region
indices, output aliases, float32 overflow, cancelled normals, coplanar
plane-distance cancellation, sliver-normal uncertainty, and signed-volume
cancellation under large translation. The CLI smoke fixture is a 2 m box and a
concentric 2.02 m box in MM/Z-up: each garment corner is 10 mm beyond the body
on all three axes, independently giving `sqrt(3) × 10 = 17.320508… mm` vertex
clearance and zero surface intersections.
