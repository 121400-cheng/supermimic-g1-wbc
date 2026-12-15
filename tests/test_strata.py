"""Plan admission, swept sole geometry, receipt identity and evidence integrity."""

from copy import deepcopy
import numpy as np
import pytest
from tools import (
    strata_contact as contact,
    strata_geometry as geometry,
    eval_strata as ev,
)


def test_section_horizontal_sloped_vertical_and_missing():
    a = np.array([[-0.1, 0.05], [-0.04, 0.16], [0, 0.07], [0.04, 0.015]])
    b = np.array([[0.1, 0.05], [0.04, 0.24], [0, 0.04], [0.05, 0.015]])
    got = geometry.section(a, b, 0.010)
    np.testing.assert_allclose(
        got[:3], [0.04, 0.2 - 0.010 * np.sqrt(2), 0.030], atol=1e-10
    )
    assert np.isinf(got[3])
    np.testing.assert_allclose(geometry.section(b, a, 0.010), got)


def test_swept_crossing_between_samples():
    v = np.zeros((2, 2, 7, 2))
    v[0, :, :, 0] = -0.025
    v[1, :, :, 0] = 0.025
    v[:, :, :, 1] = 0.013
    v[:, :, 6, 1] = 0.009
    sampled, swept = geometry.sweep(v, np.full(7, 0.01))
    assert np.isinf(sampled).all()
    np.testing.assert_allclose(swept, [-0.001])


def arrival_fixture():
    seq = np.array([0, 1, 1, 3, 4])
    p = dict(
        packet_seq=seq,
        applied_seq=seq,
        stop=np.zeros(5),
        send_age_us=np.array([0, 2000, 4000, 2000, 2000]),
    )
    d = {n: np.zeros(5) for n in contact.DIAG}
    d.update(
        tick=np.arange(5),
        packet=seq,
        stage=np.array([1, 1, 2, 3, 0]),
        fresh=np.array([0, 1, 0, 1, 1]),
        arrival_ms=p["send_age_us"] / 1000,
        receiving=(seq > 0).astype(int),
    )
    d["send_k"][:] = [1.0, 2.0, -1.0, -0.2, 0.0]
    d["in_k"][:] = [0.0, 1.0, 1.0, -1.0, -0.2]
    d["out_k"][:] = [0.0, 0.5, 0.4, -0.6, -0.2]
    return p, d


def test_holds_are_not_new_packets():
    p, d = arrival_fixture()
    r = contact.receiver_metrics(p, d, "receive")
    assert (r["corrected"], r["hold_corrected"], r["rx_new"]) == (3, 1, 3)
    assert (r["before_max"], r["after_max"]) == (2.0, 1.0)
    assert r["first_install_ms"] == 2


@pytest.mark.parametrize(
    "key,value",
    [("out_k", -0.2), ("out_k", 1.5), ("fresh", 1), ("in_k", 2.0), ("arrival_ms", 2.0)],
)
def test_wrong_command_age_and_reversed_sign_rejected(key, value):
    p, d = arrival_fixture()
    d[key][2] = value
    with pytest.raises(ValueError):
        contact.receiver_metrics(p, d, "receive")


def test_frozen_primary():
    out = contact.OUT
    if not out.exists():
        pytest.skip("Requires Strata reports")
    data = ev.read(out)
    source = ev.REVIEW / "summary.json"
    if not source.exists():
        source = ev.ROOT / "matrix.json"
    p = ev.read(source)["protocol"]
    assert p["screen"] == ev.SCREEN and p["arms"] == list(ev.ARMS)
    cases = p["cases"]
    assert len({c["course"] for c in cases if c["group"] in ev.GROUPS}) == 5
    assert len({c["case"] for c in cases if c["group"] == "regression"}) == 13
    for c in cases:
        if c["group"] in ev.GROUPS:
            assert c["split"] == "holdout" and c["budget_ms"] == 8
    stats = contact.aggregate(data["rows"], cases)
    assert stats == data["stats"]
    assert {
        a: contact.decide(data["rows"], stats, a) for a in ev.SCREEN["candidates"]
    } == data["gates"]
    assert not data["promote"]
    rows = deepcopy(data["rows"])
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        contact.aggregate(rows, cases)


def test_export_and_tamper():
    from tools import strata_review as review

    if not (ev.REVIEW / "index.html").exists():
        pytest.skip("Build offline evidence")
    files = {
        name: (ev.REVIEW / name).read_bytes()
        for name in (*review.EXTRA, *review.INPUTS)
    }
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    files["geometry.json"] += b" "
    with pytest.raises(ValueError):
        review.render(files)


def test_conditional_slew_floor():
    from tools.strata_slew import count

    # Same direction then sign withdrawal then release. Only the latter two
    # exceed 0.6 under every legal command given the previous installation.
    raw = np.zeros((5, 6))
    raw[:, 2] = [0, 1.5, -1, -1, 0]
    out = raw.copy()
    out[:, 2] = [0, 1, 0, -0.8, 0]
    assert count(raw, out) == dict(above600=4, above950=2, forced600=2, peak=1.0)
    out[2, 2] = 0.4
    with pytest.raises(ValueError):
        count(raw, out)
