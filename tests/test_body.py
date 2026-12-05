import numpy as np

from button_studio.body import REGION_NAMES, make_mannequin, region_index_for_y
from button_studio.mesh import signed_volume, validate_body


def test_mannequin_is_valid_closed_body():
    body = make_mannequin()
    facts = validate_body(body)
    assert facts["watertight"] is True
    assert facts["outward_oriented"] is True
    assert signed_volume(body.vertices, body.faces) > 0.0


def test_mannequin_regions():
    body = make_mannequin()
    assert list(body.region_names) == REGION_NAMES
    # Region index is monotone with height.
    ys = body.vertices[:, 1]
    idx = body.region
    order = np.argsort(ys)
    assert np.all(np.diff(idx[order]) >= 0)


def test_mannequin_deterministic_build():
    a = make_mannequin()
    b = make_mannequin()
    assert a.sha256() == b.sha256()
    assert np.array_equal(a.vertices, b.vertices)
    assert np.array_equal(a.faces, b.faces)


def test_region_index_for_y():
    idx = region_index_for_y(np.array([0.0, 0.2, 0.5, 1.0, 1.4]))
    # 0.0→hem(0), 0.2→hem(0), 0.5→hip(1), 1.0→waist(2), 1.4→neck(4)
    assert list(idx) == [0, 0, 1, 2, 4]
