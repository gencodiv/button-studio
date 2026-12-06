# Performance — v0.2.0 BVH and predicate fast paths

v0.2.0 adds conservative floating-point fast filters in front of the exact
rational arithmetic. **Boolean intersection predicates agree with the exact
rational reference** (for non-degenerate triangles, pinned by frozen
CPU-independent digests), **nearest-query outputs match the unfiltered
pre-v0.2.0 BVH traversal bit-for-bit on the host CPU** (including
tie-breaking), and **full `inspect()` checks verify exact intersection counts,
gate verdicts, analytic clearances, and same-host byte-determinism**
(`tests/test_fast_path_equivalence.py`).
Note that float64 BLAS reductions used in nearest-point arithmetic can differ
by 1 ULP across CPU ISA paths (such as AVX2 vs AVX-512), so the test suite
compares the optimized BVH traversal directly against the unfiltered reference
traversal on the host CPU and freezes only CPU-independent exact boolean and
topology results.

## What changed

The broad phase used to send every leaf pair whose *node* boxes overlapped
straight to the exact narrow phase, and the nearest query re-ran exact
point-to-triangle refinement over whole subtrees. The hot paths now run
sound filters first, in order of cheapness:

1. **Per-triangle AABB pruning (broad phase).** Candidate pairs are emitted
   only when the two *triangle* boxes overlap. Box bounds are exact min/max
   of vertex coordinates and the test is pure comparison, so no intersecting
   pair is ever dropped. On the mannequin fixture this removes ~95% of the
   pairs that previously reached `tri_tri_intersect` (120,990 → ~5,500
   calls per self-intersection check).
2. **Exact shared-vertex acceptance.** Closed triangles sharing a vertex
   always intersect; a bit-pattern vertex comparison decides those pairs
   without arithmetic (coincident/contact surfaces).
3. **Reordered plane culling.** `tri_tri_intersect` computes the float64
   plane distances first and only derives the normal error bounds when a
   same-side rejection is actually possible. Rejection still requires the
   established reliability margin — borderline pairs always fall through to
   exact rational plane/interval predicates.
4. **Provably-non-coplanar adjacent pairs.** A pair is provably non-coplanar
   when *any* plane distance exceeds its sound error bound (shared vertices
   lie exactly on the plane, so the test must be "any", not "all"). Those
   pairs skip the exact coplanarity machinery; shared-edge pairs then return
   proper immediately.
5. **Coplanar proper fast paths.** Edge-sharing coplanar triangles whose
   opposite vertices lie provably on opposite sides of the shared-edge line
   overlap only on that edge; vertex-sharing coplanar triangles separated by
   a provable line through the shared vertex meet only there. Both use the
   same 16-eps orientation margin as the coplanar overlap test and fall
   through to exact clipping on any uncertainty.
6. **Segment-triangle prefilters.** Opposite-edge piercing tests first check
   3D box separation and provable one-sided plane placement before converting
   anything to `Fraction`.
7. **Nearest-query box lower bounds.** Each triangle's AABB distance minus a
   conservative margin (8 eps relative + an absolute floor for gradual
   underflow) is a sound lower bound on the true distance. Triangles that
   cannot strictly improve the current best are skipped in both the float64
   pass and the exact refinement pass. Traversal order, strict-improvement
   tie-breaking, and the exact-refinement trigger are untouched; a zero best
   distance short-circuits the refinement traversal (nothing can beat 0).
8. **Cheaper inner loops.** An explicit 3-vector cross product (verified
   bit-identical to `np.cross` over 200k random pairs spanning 24 orders of
   magnitude), scalar error-bound arithmetic evaluating the same expressions
   in the same order, and vectorised plane-side reliability checks.

Exact rational arithmetic (`Fraction`) still decides every borderline,
intersecting, or tie-critical case. The filters only *reject* or *accept*
when the answer is provable; they never approximate a decision.

## Measured timings

Machine: Linux x86-64, CPython 3.12.3, NumPy 2.x (system interpreter).
Before = v0.1.0 code (HEAD `f75e39e`), after = v0.2.0. Same inputs, same
process conditions; report digests verified identical across every pair of
runs.

| Workload | Before | After | Speedup |
| --- | --- | --- | --- |
| Full test suite (`pytest -q`) | 304.84 s (146 tests) | 70.23 s (204 tests, incl. 58 new) | 4.34× |
| `inspect-meshes`, 8,832-face sphere body + 10 mm offset shell (4,418 vertices each) | 58.19 s | 12.11 s | 4.81× |
| `dress-and-inspect` default mannequin fixture (2,306-vertex body, ~7k samples) | 18.49 s | 3.55 s | 5.20× |
| `dress-and-inspect` contact fixture (ease = 0, exact refinement at every sample) | 30.16 s | 4.82 s | 6.25× |

The 58 new tests (equivalence corpora + grade-compare unit/CLI tests) add
~12 s; the original 146 tests alone run ~5.2× faster than the v0.1.0 suite.

The frozen mannequin digest
`d8e6572ba4c2a07ea49a26cfe2826351d479b156b268f3a965b9ecd6774d4285`
is reproduced exactly by the optimized pipeline, and the external
inspection digest of the benchmark mesh pair is identical before/after
(`f04000cec638107a0340f3fe8795d851fb2358b81df0586b209228ca76f33cf0`).

## Equivalence verification

`tests/test_fast_path_equivalence.py` verifies deterministic equivalence across
CPUs and BLAS backends:

* nearest-query outputs `(face_index, dist2, closest_point)` — bit-level,
  including tie-breaking — compared live against the unfiltered pre-v0.2.0
  BVH traversal on the host CPU over a box, a 24×12 sphere, a 1e-6-scaled box,
  and the mannequin, queried at random points, vertices, edge midpoints, face
  centroids, and 1e-13/1e-12 offsets;
* `tri_tri_intersect` booleans (frozen CPU-independent SHA-256 digest plus
  live comparison against `_exact_tri_tri_intersect`) over all box face pairs,
  all sphere face pairs, 1,400 seeded random pairs at scales 1e-9…1e9,
  slivers, near-coplanar offsets, shared-vertex fans, translated crossings,
  and subnormal coplanar triangles (`2**-360`);
* `adjacent_tri_tri_improper` booleans (frozen CPU-independent SHA-256 digest
  plus subnormal `2**-539` overlap regression) over every adjacent pair of the
  box and sphere fixtures;
* full `inspect()` topology, gate verdicts, analytic clearance checks, and
  same-host byte-determinism for outer/inner/contact box garments.

It also asserts the optimized predicates equal the pure-exact reference
(`_exact_tri_tri_intersect`) on every corpus pair, that nearest-query
distances equal the brute-force exact minimum (with argmin membership and
exact closest-point equality), and that pipeline intersection lists equal
brute-force exact all-pairs results on jittered meshes.

## Reproducing

```bash
PYTHONPATH=src python3 -m pytest -q                 # full suite
PYTHONPATH=src python3 -m pytest tests/test_fast_path_equivalence.py -q
```

The before/after workload timings were measured by running the same
benchmark meshes through the v0.1.0 module tree and the optimized tree in
separate processes (`inspect-meshes` CLI and `dress_and_inspect` with a
fixed `wall_time_iso`), comparing wall time and report digests.
