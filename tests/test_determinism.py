from drapegauge.pipeline import dress_and_inspect

#: Frozen expected digest of the default dress-and-inspect report. Bumping
#: this is a deliberate reproducibility-contract change (see ADR.md §6).
FROZEN_DIGEST = "376c8d8f044f314d08835373cfb4a09f942a8d49aba71fb7da0e1a134b8d0bcc"

WALL_TIME = "2026-12-05T00:00:00+00:00"


def test_report_digest_is_stable_across_runs(tmp_path):
    a = dress_and_inspect(str(tmp_path / "a"), wall_time_iso=WALL_TIME)
    b = dress_and_inspect(str(tmp_path / "b"), wall_time_iso=WALL_TIME)
    assert a.report["provenance"]["digest"] == b.report["provenance"]["digest"]


def test_report_digest_is_frozen(tmp_path):
    out = dress_and_inspect(str(tmp_path / "out"), wall_time_iso=WALL_TIME)
    assert out.report["provenance"]["digest"] == FROZEN_DIGEST


def test_wall_time_does_not_enter_digest(tmp_path):
    a = dress_and_inspect(str(tmp_path / "a"), wall_time_iso="2026-01-01T00:00:00+00:00")
    b = dress_and_inspect(str(tmp_path / "b"), wall_time_iso="2026-12-31T23:59:59+00:00")
    assert a.report["provenance"]["digest"] == b.report["provenance"]["digest"]
