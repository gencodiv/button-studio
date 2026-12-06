"""Fast-path filters must be exactly equivalent to the pure-exact reference.

The BVH broad phase, triangle-triangle test, adjacent-pair test, and nearest
query use conservative floating-point filters (box separation, sound
plane-distance margins, box lower bounds) before exact rational arithmetic.
Two contracts are verified here:

1. *Bit-identical preservation*: digests of nearest-query outputs,
   intersection booleans, and full inspection results were frozen against
   the pre-optimization implementation on deterministic random, adversarial,
   and fixture corpora. Any change to a result — including tie-breaking —
   breaks these tests.
2. *Exact equivalence*: the optimized predicates agree with the pure-exact
   rational reference on every corpus pair, and nearest-query distances
   equal the brute-force exact minimum.
"""

import hashlib

import numpy as np
import pytest

from button_studio.analytic import make_box, make_sphere
from button_studio.body import make_mannequin
from button_studio.geometry import (
    BVH,
    _exact_point_triangle_closest,
    _exact_tri_tri_intersect,
    adjacent_tri_tri_improper,
    point_triangle_closest,
    tri_tri_intersect,
)
from button_studio.inspect import InspectConfig, inspect
from button_studio.mesh import Mesh

# Frozen against the pre-optimization implementation (2026-12-06).
NEAREST_BOX = "763afa841bef355ea094b42ad0a14f96a9f42495cdf3bd4721e1da35c42560a2"
NEAREST_SPHERE = "87626cb1b442c7b4855fdbc1a1c8ff251bd35f1b95123e0e3e98bfeac5171fc3"
NEAREST_TINY_BOX = "a2c6dd4806383d98a94a8a093a13e8373fc32588f856becaed440e87c768717e"
NEAREST_MANNEQUIN = "17106a8dd38c499de552253d2a63b1f0af257149fe5889d7ccd2450164d10850"
TRI_TRI = "4077e3384c9d08fc5fe9e0fad5576e1ecb8effb5a431b05d489a9380a067615b"
ADJACENT = "15cb4a12c6f51dfe90623a59dbc805fea4cb7d205d7557dd444991012bb5512a"
INSPECT_OUTER = "de4937535c203ea3f961686a13e031a3d1bce58f5b6c313e2e84612e6c3f2b49"
INSPECT_INNER = "938af35d9b22e14a123f7a94f85050c08973922168fa547e0aad9bad828f2f47"
INSPECT_CONTACT = "f7233ef29c4433fb7925331421c4791c4cb52d350343c4d92ae3882dc13af9f2"


def _h():
    return hashlib.sha256()


def _nearest_digest(mesh, points):
    bvh = BVH(mesh.vertices, mesh.faces)
    acc = _h()
    for p in points:
        fi, d2, q = bvh.nearest(np.asarray(p, dtype=np.float64))
        acc.update(str(fi).encode())
        acc.update(float(d2).hex().encode())
        acc.update(np.asarray(q, dtype=np.float64).tobytes())
    return acc.hexdigest()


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


def test_nearest_outputs_are_bit_identical_to_frozen_reference():
    # One shared RNG consumed in fixture order, exactly as when the
    # reference digests were frozen.
    rng = np.random.default_rng(7)
    box = make_box((0.5, 0.7, 0.9))
    fixtures = [
        (box, 60, NEAREST_BOX),
        (make_sphere(1.0, 24, 12), 60, NEAREST_SPHERE),
        (Mesh(vertices=box.vertices * 1e-6, faces=box.faces, name="tiny"), 60, NEAREST_TINY_BOX),
        (make_mannequin(), 40, NEAREST_MANNEQUIN),
    ]
    for mesh, n_far, expected in fixtures:
        digest = _nearest_digest(mesh, _surface_points(mesh, rng, n_far))
        assert digest == expected, mesh.name


def test_tri_tri_booleans_are_bit_identical_to_frozen_reference():
    acc = _h()
    for pair in _tri_pairs_corpus():
        acc.update(b"1" if tri_tri_intersect(*pair) else b"0")
    assert acc.hexdigest() == TRI_TRI


def test_tri_tri_fast_path_equals_pure_exact_reference():
    for pair in _tri_pairs_corpus():
        assert tri_tri_intersect(*pair) == _exact_tri_tri_intersect(*pair), pair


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
    "garment_half, expected",
    [
        ((0.51, 0.71, 0.91), INSPECT_OUTER),
        ((0.49, 0.69, 0.89), INSPECT_INNER),
        ((0.5, 0.7, 0.9), INSPECT_CONTACT),
    ],
)
def test_inspection_results_are_bit_identical_to_frozen_reference(
    garment_half, expected
):
    body = make_box((0.5, 0.7, 0.9))
    garment = make_box(garment_half)
    res = inspect(body, garment, InspectConfig(face_sample_scheme="centroid"))
    acc = _h()
    acc.update(res.sample_sdf_m.tobytes())
    acc.update(str(res.body_garment_intersections).encode())
    acc.update(str(res.garment_self_intersections).encode())
    acc.update(str(res.percentiles_mm()).encode())
    acc.update(str((res.passed, res.failing_gates)).encode())
    assert acc.hexdigest() == expected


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
