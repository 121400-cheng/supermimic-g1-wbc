"""Ascent cross-backend probes and Harbor admission checks. No simulation."""

import numpy as np
import pytest

from tools.harbor_next import transfer as tr
from tools.harbor_timing.plan import csv_bytes


def test_probe_archive_and_bounds():
    receipt = tr.raw(tr.OUT / "evidence.json")
    assert receipt["manifest"] == tr.digest(tr.BASE) == tr.LOCK
    assert receipt["independent_engine"] == "not tested"
    assert receipt["distinct_warp_payloads"] == 2
    # A source-only checkout has no local runs. It must explicitly refuse
    # recomputation rather than silently promoting the published summary.
    if not tr.ARCHIVE.exists() or not (tr.ROOT / tr.META).exists():
        with pytest.raises(ValueError, match="Missing local probe|joint metadata"):
            tr.report()
        return
    rows, evidence = tr.report()
    assert evidence == receipt
    assert csv_bytes(rows) == (tr.OUT / "samples.csv").read_bytes()
    assert len(rows) == 60
    aligned = [
        r for r in rows if r["mode"] == "tick" and r["reference_group"] == "contact"
    ]
    peak = max(aligned, key=lambda r: r["peak_velocity_rad_s"])
    assert peak["time_ms"] == 16 and peak["peak_velocity_tick"] == 240
    assert peak["peak_velocity_joint"] == "left_ankle_roll_joint"
    assert peak["peak_velocity_rad_s"] == pytest.approx(0.0091750966)
    assert not any(
        r["windows_above_velocity_limit"] for r in rows if r["mode"] != "original"
    )
    assert all(
        r["windows_above_velocity_limit"] == 12 for r in rows if r["mode"] == "original"
    )


def test_existing_forks_reject_mismatched_applied_inputs():
    controls = tr.harbor_controls()
    assert controls == tr.raw(tr.OUT / "controls.json")
    for width, frames, first in (("262", 1430, 4156000), ("267", 1456, 4100000)):
        pairs = controls[width]
        assert pairs["noop"]["frames"] == frames and pairs["noop"]["comparable"]
        assert pairs["shadow"]["first_command_difference_us"] == first
        assert not pairs["shadow"]["comparable"]
        assert "transition_offsets_us" not in pairs["shadow"]


def test_event_matching_and_observability():
    x = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    y = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert tr.align_events(x, y) == [2000, -2000]
    for bad in (None, y[:-1], [0] * 10, [1] * 10, [float("nan")] * 10):
        with pytest.raises(ValueError):
            tr.align_events(x, bad)
    with pytest.raises(ValueError, match="Invalid event samples"):
        tr.align_events(x, y, np.arange(10) * 1000)


def test_missing_telemetry_does_not_imply_agreement():
    row = dict(
        tick="0", now="0", pre="a" * 64, applied="b" * 64, support="LR", wall="-"
    )
    for k, v in (("wall", ""), ("applied", ""), ("pre", ""), ("now", "1")):
        both = [dict(row, **{k: v})]
        with pytest.raises(ValueError):
            tr.screen_inputs(both, both)
    with pytest.raises(ValueError, match="Truncated"):
        tr.screen_inputs([row], [row, dict(row, now="2000", tick="1")])


def fixture():
    names = [f"j{i}" for i in range(29)]
    q = np.zeros((24, 11, 36))
    q[:, :, 3] = 1
    q[:, :, :3] = [1, 2, 3]
    q[:, :, 7:] = np.arange(29)
    v = np.zeros((24, 11, 35))
    v[:, :, 6:] = np.arange(29) + 100
    t = np.zeros((24, 10, 29))
    t[:] = np.arange(29) + 200
    return dict(
        data=dict(q=q, v=v, torque=t),
        names=names,
        order=names[::-1],
        time_us=tr.GRID_US,
        frame=tr.FRAME,
        units=tr.UNITS,
        origin=[1, 2, 3],
    )


def test_permuted_hinges_translation_and_quaternion_sign():
    src = fixture()
    q, v, t = tr.canonical(**src)
    assert (q[:, :, :3] == 0).all()
    assert q[0, 0, 7] == 28 and v[0, 0, 6] == 128 and t[0, 0, 0] == 228
    assert src["data"]["q"][0, 0, 7] == 0
    quat = q[0, :, 3:7]
    assert np.allclose(tr.rotation_error(quat, -quat), 0)
    assert np.allclose(tr.rotation_error(quat, quat[:, ::-1]), np.pi)


@pytest.mark.parametrize(
    "key,value",
    [
        ("order", ["j0"] * 29),
        ("names", ["j0"] * 29),
        ("time_us", tr.GRID_US + 1),
        ("origin", [0, 0, float("nan")]),
        ("frame", "Z_up_xyzw"),
        ("units", ("mm", "rad", "m/s", "rad/s", "Nm")),
    ],
)
def test_reject_unmatched_schema(key, value):
    with pytest.raises(ValueError):
        tr.canonical(**dict(fixture(), **{key: value}))


def test_damaged_probes(tmp_path):
    record = tr.raw(tr.BASE)
    path = tmp_path / "reference.npz"
    with pytest.raises(ValueError, match="Missing local probe"):
        tr.read_probe(path, record, [], [])
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed probe"):
        tr.read_probe(path, record, [], [])
    d = fixture()
    d["data"]["v"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        tr.canonical(**d)
