import numpy as np

from button_studio.body import make_mannequin
from button_studio.garment import GarmentSpec, build_garment
from button_studio.glb import clearance_to_color, read_glb, write_glb
from button_studio.inspect import inspect


def test_clearance_color_ramp_signs():
    ease = clearance_to_color(np.array([0.02]))  # +20 mm → blue
    penetr = clearance_to_color(np.array([-0.02]))  # -20 mm → red
    contact = clearance_to_color(np.array([0.0]))  # white
    assert ease[0, 2] > ease[0, 0]  # b > r (blue)
    assert penetr[0, 0] > penetr[0, 1]  # r > g (red)
    assert np.allclose(contact[0], [1.0, 1.0, 1.0])


def test_glb_roundtrip_and_readback(tmp_path):
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=12.0))
    res = inspect(body, garment)
    colors = clearance_to_color(res.sample_sdf_m[res.sample_kinds == 0])

    path = str(tmp_path / "dress.glb")
    write_glb(garment, colors, body, path)

    rb = read_glb(path)
    assert set(rb.keys()) == {"garment", "body"}

    g = rb["garment"]
    b = rb["body"]
    assert np.allclose(g["positions"].astype(np.float64), garment.vertices, atol=1e-5)
    assert np.allclose(b["positions"].astype(np.float64), body.vertices, atol=1e-5)
    assert np.array_equal(g["indices"], garment.faces)
    assert np.array_equal(b["indices"], body.faces)
    assert np.allclose(g["colors"].astype(np.float64), colors, atol=1e-3)


def test_glb_readback_marks_penetrating_region(tmp_path):
    body = make_mannequin()
    garment = build_garment(body, GarmentSpec(ease_mm=-5.0))
    res = inspect(body, garment)
    colors = clearance_to_color(res.sample_sdf_m[res.sample_kinds == 0])
    path = str(tmp_path / "penetrate.glb")
    write_glb(garment, colors, body, path)

    rb = read_glb(path)["garment"]
    # A penetrating (negative clearance) vertex reads back as reddish (r > g).
    vertex_colors = rb["colors"].astype(np.float64)
    reddish = vertex_colors[:, 0] > vertex_colors[:, 1]
    assert int(reddish.sum()) > 0
    # The readback colors encode the same classification as the measurement.
    assert res.classification_counts()["penetrating"] > 0
