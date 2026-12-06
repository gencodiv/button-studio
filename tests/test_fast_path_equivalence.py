"""Fast-path filters must match the exact reference and unfiltered BVH.

The BVH broad phase, triangle-triangle test, adjacent-pair test, and nearest
query use conservative floating-point filters (box separation, sound
plane-distance margins with subnormal floors, box lower bounds) before exact
rational arithmetic. Two contracts are verified here:

1. *Bit-identical preservation on the host CPU*: nearest-query outputs are
   compared live against the unfiltered pre-v0.2.0 BVH traversal (avoiding
   CPU/BLAS ISA differences in float64 reductions), while CPU-independent
   boolean intersection corpora are pinned by frozen SHA-256 digests.
2. *Exact equivalence*: the optimized predicates agree with the pure-exact
   rational reference on every corpus pair (including subnormal scales), and
   nearest-query distances equal the brute-force exact minimum.
"""

import hashlib

import numpy as np
import pytest

from button_studio.analytic import make_box, make_sphere
from button_studio.body import make_mannequin
from button_studio.geometry import (
    BVH,
    _aabb_sq_distance,
    _exact_point_triangle_closest,
    _exact_segment_triangle_beyond_shared,
    _exact_tri_tri_intersect,
    adjacent_tri_tri_improper,
    point_triangle_closest,
    tri_tri_intersect,
)
from button_studio.inspect import InspectConfig, inspect
from button_studio.mesh import Mesh

# CPU-independent boolean digests frozen against the pre-optimization implementation.
TRI_TRI = "4077e3384c9d08fc5fe9e0fad5576e1ecb8effb5a431b05d489a9380a067615b"
ADJACENT = "15cb4a12c6f51dfe90623a59dbc805fea4cb7d205d7557dd444991012bb5512a"


def _h():
    return hashlib.sha256()


def _unfiltered_bvh_nearest(bvh: BVH, p: np.ndarray):
    """Pre-v0.2.0 BVH nearest traversal without per-triangle box pruning."""
    best_fi = -1
    best_d2 = np.inf
    best_q = None

    def visit(node):
        nonlocal best_fi, best_d2, best_q
        if node is None:
            return
        if _aabb_sq_distance(p, node.lo, node.hi) >= best_d2:
            return
        if node.triangles is not None:
            for t in node.triangles:
                a = bvh.vertices[bvh.faces[t, 0]]
                b = bvh.vertices[bvh.faces[t, 1]]
                c = bvh.vertices[bvh.faces[t, 2]]
                q, dist2 = point_triangle_closest(p, a, b, c)
                if dist2 < best_d2:
                    best_fi = t
                    best_d2 = dist2
                    best_q = q
        else:
            dl = _aabb_sq_distance(p, node.left.lo, node.left.hi)
            dr = _aabb_sq_distance(p, node.right.lo, node.right.hi)
            if dl <= dr:
                visit(node.left)
                visit(node.right)
            else:
                visit(node.right)
                visit(node.left)

    visit(bvh.root)
    extent = bvh.root.hi - bvh.root.lo
    mesh_scale = float(np.dot(extent, extent))
    if best_fi >= 0 and best_d2 <= 1e-6 * mesh_scale:
        a = bvh.vertices[bvh.faces[best_fi, 0]]
        b = bvh.vertices[bvh.faces[best_fi, 1]]
        c = bvh.vertices[bvh.faces[best_fi, 2]]
        best_q, best_d2 = _exact_point_triangle_closest(p, a, b, c)

        def visit_exact(node):
            nonlocal best_fi, best_d2, best_q
            if node is None or _aabb_sq_distance(p, node.lo, node.hi) > best_d2:
                return
            if node.triangles is not None:
                for t in node.triangles:
                    a = bvh.vertices[bvh.faces[t, 0]]
                    b = bvh.vertices[bvh.faces[t, 1]]
                    c = bvh.vertices[bvh.faces[t, 2]]
                    q, dist2 = _exact_point_triangle_closest(p, a, b, c)
                    if dist2 < best_d2:
                        best_fi = t
                        best_d2 = dist2
                        best_q = q
                return
            dl = _aabb_sq_distance(p, node.left.lo, node.left.hi)
            dr = _aabb_sq_distance(p, node.right.lo, node.right.hi)
            if dl <= dr:
                visit_exact(node.left)
                visit_exact(node.right)
            else:
                visit_exact(node.right)
                visit_exact(node.left)

        visit_exact(bvh.root)
    return best_fi, float(best_d2), best_q


def _surface_points(mesh, rng, n_far=60):
    pts = [rng.uniform(-1.5, 1.5, size=3) for _ in range(n_far)]
    v, f = mesh.vertices, mesh.faces
    nv = min(len(v), 40)
    nf = min(len(f), 30)
    for i in range(nv):
        pts.append(v[i].copy())
        pts.append(v[i] + np.array([1e-13, -1e-13, 1e-13]))
        pts.append(v[i] * 1.0000000000001)
    for t in range(nf):
        a, b, c = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        pts.append((a + b + c) / 3.0)
        pts.append((a + b) / 2.0)
        pts.append((a + b + c) / 3.0 + np.array([0.0, 1e-12, 0.0]))
    return pts


def _tri_pairs_corpus():
    rng = np.random.default_rng(20261206)
    pairs = []
    box = make_box((0.5, 0.7, 0.9))
    for i in range(box.n_faces):
        for j in range(box.n_faces):
            pairs.append((*box.face_vertices(i), *box.face_vertices(j)))
    sph = make_sphere(1.0, 12, 6)
    for i in range(sph.n_faces):
        for j in range(i + 1, sph.n_faces):
            pairs.append((*sph.face_vertices(i), *sph.face_vertices(j)))
    for _ in range(800):
        pairs.append(tuple(rng.uniform(-1.0, 1.0, size=3) for _ in range(6)))
    for scale in (1e-9, 1e-3, 1.0, 1e3, 1e9):
        for _ in range(120):
            pairs.append(
                tuple(rng.uniform(-1.0, 1.0, size=3) * scale for _ in range(6))
            )
    for _ in range(200):
        a = rng.uniform(-1, 1, size=3)
        b = a + rng.uniform(-1, 1, size=3)
        c = a + (b - a) * rng.uniform(0.2, 0.8) + np.array([0.0, 0.0, 1e-14])
        d = a + rng.uniform(-0.2, 0.2, size=3)
        e = b + rng.uniform(-0.2, 0.2, size=3)
        f = c + np.array([0.0, 0.0, rng.uniform(-1e-12, 1e-12)])
        pairs.append((a, b, c, d, e, f))
    base = (
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    for off in (0.0, 1e-15, 1e-13, 1e-10, 1e-6, 0.5, -0.5, 2.0):
        for shift in (0.0, 1e-14, 0.25):
            d = np.array([0.2 + shift, 0.2, -0.5 + off])
            e = np.array([0.2 + shift, 0.2, 0.5 + off])
            f = np.array([0.8 + shift, 0.2, 0.0 + off])
            pairs.append((*base, d, e, f))
    for t in np.linspace(-0.5, 1.5, 25):
        a, b, c = base
        pairs.append((a, b, c, b, np.array([t, 1.0, 0.0]), np.array([t, 0.0, 1.0])))
    return pairs


def test_nearest_outputs_match_unfiltered_bvh_bit_for_bit():
    """Optimized BVH.nearest matches the pre-v0.2.0 unfiltered traversal
    bit-for-bit (face index, distance, closest point, tie-breaking) on the
    host CPU across every corpus, independent of CPU/BLAS ISA."""
    rng = np.random.default_rng(7)
    box = make_box((0.5, 0.7, 0.9))
    fixtures = [
        (box, 60),
        (make_sphere(1.0, 24, 12), 60),
        (Mesh(vertices=box.vertices * 1e-6, faces=box.faces, name="tiny"), 60),
        (make_mannequin(), 40),
    ]
    for mesh, n_far in fixtures:
        bvh = BVH(mesh.vertices, mesh.faces)
        for point in _surface_points(mesh, rng, n_far):
            p = np.asarray(point, dtype=np.float64)
            fi, d2, q = bvh.nearest(p)
            ref_fi, ref_d2, ref_q = _unfiltered_bvh_nearest(bvh, p)
            assert fi == ref_fi, (mesh.name, p, fi, ref_fi)
            assert d2 == ref_d2, (mesh.name, p, d2, ref_d2)
            assert np.array_equal(q, ref_q), (mesh.name, p, q, ref_q)


def test_tri_tri_booleans_are_bit_identical_to_frozen_reference():
    acc = _h()
    for pair in _tri_pairs_corpus():
        acc.update(b"1" if tri_tri_intersect(*pair) else b"0")
    assert acc.hexdigest() == TRI_TRI


def test_tri_tri_fast_path_equals_pure_exact_reference():
    for pair in _tri_pairs_corpus():
        assert tri_tri_intersect(*pair) == _exact_tri_tri_intersect(*pair), pair


def test_subnormal_coplanar_and_adjacent_triangles_match_exact_reference():
    """Subnormal plane intermediates must fall back to exact Fraction math."""
    # Inner triangle wholly inside a coplanar triangle at scale 2**-360.
    s = 2.0**-360
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 3.0 * s, 2.0 * s])
    c = np.array([-7.0 * s, 2.0 * s, -8.0 * s])
    d = (b + c) / 4.0
    e = b / 2.0 + c / 4.0
    f = b / 4.0 + c / 2.0
    assert _exact_tri_tri_intersect(a, b, c, d, e, f) is True
    assert tri_tri_intersect(a, b, c, d, e, f) is True
    assert _exact_segment_triangle_beyond_shared(d, e, a, b, c, a) is True

    # Adjacent edge-sharing triangles overlapping with positive area at t = 2**-539.
    t = 2.0**-539
    a2 = np.array([0.0, 0.0, 0.0])
    b2 = np.array([-7.0 * t, 5.0 * t, 3.0])
    c2 = np.array([-t, -t, 6.0])
    assert adjacent_tri_tri_improper(a2, b2, c2, a2, b2, b2 + c2, 2, None) is True


def test_adjacent_booleans_are_bit_identical_to_frozen_reference():
    acc = _h()
    for mesh in (make_box((0.5, 0.7, 0.9)), make_sphere(1.0, 24, 12)):
        v, f = mesh.vertices, mesh.faces
        for i in range(mesh.n_faces):
            for j in range(i + 1, mesh.n_faces):
                shared = set(f[i].tolist()) & set(f[j].tolist())
                if not shared:
                    continue
                sv = v[min(shared)] if len(shared) == 1 else None
                r = adjacent_tri_tri_improper(
                    *mesh.face_vertices(i), *mesh.face_vertices(j), len(shared), sv
                )
                acc.update(b"1" if r else b"0")
    assert acc.hexdigest() == ADJACENT


@pytest.mark.parametrize(
    "garment_half, expected_passed, expected_intersections, expected_median_mm",
    [
        ((0.51, 0.71, 0.91), True, 0, 10.0),
        ((0.49, 0.69, 0.89), False, 0, -10.0),
        ((0.5, 0.7, 0.9), False, 108, 0.0),
    ],
)
def test_inspection_results_match_exact_topology_and_determinism(
    garment_half, expected_passed, expected_intersections, expected_median_mm
):
    body = make_box((0.5, 0.7, 0.9))
    garment = make_box(garment_half)
    res1 = inspect(body, garment, InspectConfig(face_sample_scheme="centroid"))
    res2 = inspect(body, garment, InspectConfig(face_sample_scheme="centroid"))
    assert res1.passed is expected_passed
    assert len(res1.body_garment_intersections) == expected_intersections
    assert res1.garment_self_intersections == []
    assert res1.percentiles_mm()["p50"] == pytest.approx(expected_median_mm, abs=1e-9)
    # Exact same-host determinism.
    assert np.array_equal(res1.sample_sdf_m, res2.sample_sdf_m)
    assert res1.body_garment_intersections == res2.body_garment_intersections
    assert res1.failing_gates == res2.failing_gates


@pytest.mark.parametrize(
    "mesh",
    [make_box((0.5, 0.7, 0.9)), make_sphere(1.0, 16, 8)],
    ids=["box", "sphere"],
)
def test_nearest_distance_equals_brute_force_minimum(mesh):
    """Distance equality and argmin membership; tie order is BVH-defined.

    In the exact-refinement regime the returned distance must equal the
    brute-force exact rational minimum bit-for-bit, the returned face must
    achieve it, and the returned point must be the exact closest point on
    that face. Far from the surface the float64 pass is authoritative and
    must equal the brute-force float minimum.
    """
    rng = np.random.default_rng(11)
    bvh = BVH(mesh.vertices, mesh.faces)
    v, f = mesh.vertices, mesh.faces
    extent = bvh.root.hi - bvh.root.lo
    mesh_scale = float(np.dot(extent, extent))
    pts = [rng.uniform(-1.2, 1.2, size=3) for _ in range(20)]
    for i in range(0, len(v), max(1, len(v) // 15)):
        pts.append(v[i].copy())
        pts.append(v[i] + np.array([1e-13, 0.0, 0.0]))
    for t in range(0, len(f), max(1, len(f) // 10)):
        pts.append(v[f[t]].mean(axis=0))
    for p in pts:
        fi, d2, q = bvh.nearest(p)
        if d2 <= 1e-6 * mesh_scale:
            exact = [
                _exact_point_triangle_closest(p, v[f[t, 0]], v[f[t, 1]], v[f[t, 2]])
                for t in range(len(f))
            ]
            best = min(dd for _, dd in exact)
            assert d2 == best, (p, d2, best)
            assert exact[fi][1] == best
            assert np.array_equal(q, exact[fi][0])
        else:
            floats = [
                point_triangle_closest(p, v[f[t, 0]], v[f[t, 1]], v[f[t, 2]])
                for t in range(len(f))
            ]
            best = min(dd for _, dd in floats)
            assert d2 == best, (p, d2, best)
            assert floats[fi][1] == best
            assert np.array_equal(q, floats[fi][0])


def test_body_garment_intersections_equal_brute_force_exact():
    body = make_box((0.5, 0.7, 0.9))
    rng = np.random.default_rng(3)
    # A garment shell with random per-vertex radial jitter: some triangles
    # pierce the body, some float clear, some touch.
    garment_verts = body.vertices * 1.02 + rng.uniform(-0.03, 0.03, size=body.vertices.shape)
    garment = Mesh(vertices=garment_verts, faces=body.faces, name="jittered")
    res = inspect(body, garment, InspectConfig(face_sample_scheme="none"))
    exact_hits = set()
    for i in range(body.n_faces):
        for j in range(garment.n_faces):
            if _exact_tri_tri_intersect(
                *body.face_vertices(i), *garment.face_vertices(j)
            ):
                exact_hits.add((i, j))
    assert set(res.body_garment_intersections) == exact_hits
    assert len(res.body_garment_intersections) == len(exact_hits)


def test_self_intersections_equal_brute_force_exact_on_jittered_shell():
    rng = np.random.default_rng(5)
    base = make_sphere(1.0, 12, 6)
    verts = base.vertices + rng.uniform(-0.06, 0.06, size=base.vertices.shape)
    mesh = Mesh(vertices=verts, faces=base.faces, name="jittered")
    res = inspect(make_box((2.0, 2.0, 2.0)), mesh, InspectConfig(face_sample_scheme="none"))
    exact_hits = set()
    f = mesh.faces
    v = mesh.vertices
    for i in range(mesh.n_faces):
        for j in range(i + 1, mesh.n_faces):
            shared = set(f[i].tolist()) & set(f[j].tolist())
            if shared:
                # Adjacent pairs: keep the exact adjacent predicate as the
                # reference for the shared-simplex contract.
                sv = v[min(shared)] if len(shared) == 1 else None
                improper = adjacent_tri_tri_improper(
                    *mesh.face_vertices(i), *mesh.face_vertices(j), len(shared), sv
                )
            else:
                improper = _exact_tri_tri_intersect(
                    *mesh.face_vertices(i), *mesh.face_vertices(j)
                )
            if improper:
                exact_hits.add((i, j))
    assert set(res.garment_self_intersections) == exact_hits
