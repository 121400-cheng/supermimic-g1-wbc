"""Cross-arm tests independent of the raw WSL campaign directory."""

from pathlib import Path
import json
import numpy as np
import pytest
from tools import (
    accord_contact as contact,
    accord_transition as phase,
    eval_accord as ev,
    accord_review as review,
)
from tools.step_data import sha


def test_packet_not_tick_and_full_target():
    t = np.arange(100)
    idx = np.maximum(0, t - 4)
    idx[6] = idx[5]
    d = dict(
        packet=idx + 1,
        receiving=t >= 4,
        leg=t * 0,
        ordinal=t * 0 + 1,
        installOn=t * 0,
        eta=t * 0 + 100,
    )
    pose = np.zeros((101, 37))
    for j, a in zip((0, 3, 4), "HKA", strict=True):
        d["cmd" + a] = 0.01 * (t + j)
        d["installed" + a] = d["cmd" + a][idx]
        pose[1:, 8 + j] = d["installed" + a] + (0.002 if j == 3 else 0)
    results = contact.tracking(d, pose, t == 0)
    assert results["window_knee"] == pytest.approx(2.0)
    assert results["window_rmse"] == pytest.approx(2.0 / np.sqrt(3))
    assert results["first_rx"] == 4
    d["installedK"][6] = d["cmdK"][6]
    with pytest.raises(ValueError, match="sequence"):
        contact.tracking(d, pose, t == 0)


def test_no_event_or_short_window_is_not_a_zero_error():
    d = dict(receiving=np.zeros(20), packet=np.zeros(20), leg=np.zeros(20))
    for a in "HKA":
        d["cmd" + a] = d["installed" + a] = np.zeros(20)
    z = contact.tracking(d, np.zeros((21, 37)), np.zeros(20))
    assert z["window_rmse"] is None and z["all_rmse"] is None
    assert phase.labels(dict(tick=np.arange(99)), {}, None, 0) is None


def test_switched_support_clock_and_sequence():
    r = ev.read(phase.OUT)
    assert phase.stats(r["rows"]) == r["stats"]
    for a in phase.ARMS:
        observed = [x["arms"][a] for x in r["rows"] if x["arms"][a]]
        for v in observed:
            tick = v["eta_ms"] // 2
            assert v["trace"]["tau"][tick] == v["actual_ff"]
            assert sum(x in (1, 3) for x in v["trace"]["support"][1::2]) == round(
                50 * v["duty"]
            )
            for delay, held in zip(v["trace"]["age"], v["trace"]["held"], strict=True):
                assert delay is None or 0 <= delay <= 24
                if held:
                    assert delay >= 2
    v = next(x["arms"]["accord"] for x in r["rows"] if x["arms"]["accord"])
    v["actual_ff"] = 100
    with pytest.raises(ValueError, match="Misaligned"):
        phase.stats(r["rows"])


def test_reference_controls_and_new_terrain():
    d = ev.read(contact.OUT)
    assert len(d["rows"]) == 80 and all(
        set(v["arms"]) == set(ev.ARMS) for v in d["rows"]
    )
    prior = ev.read(Path("review/g1-pact/summary.json"))["protocol"]
    old = {c["course"] for c in prior["cases"]}
    seen = {r["arms"]["strata"]["course"] for r in d["rows"] if r["group"] in ev.GROUPS}
    assert not old.intersection(seen) and len(seen) == 5
    for r in d["rows"]:
        for a, x in r["arms"].items():
            if a in contact.PREDICT:
                assert x["installSolves"] >= 2 * x["plans"]
            else:
                assert x["installSolves"] == 0
            if r["group"] == "nongap":
                assert x["pose_sha256"] == r["arms"]["strata"]["pose_sha256"]
    assert all(not all(x.values()) for x in d["gates"].values())


def test_switch_latch_against_frozen_actor():
    docs = ev.read(ev.REVIEW / "switch.json")
    for r in docs["rows"]:
        assert set(r["choices"]) <= {0, 1}
        if len(set(r["choices"])) <= 1:
            parent = r["accord"] if any(r["choices"]) else r["forecast"]
            for key in ("pose_sha256", "csv_sha256", "drive_sha256", "servo_sha256"):
                assert r["switch"][key] == parent[key]


def test_review_and_tamper():
    files = {
        name: (ev.REVIEW / name).read_bytes()
        for name in review.INPUTS + ["summary.json", "scores.csv"]
    }
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    for name in (
        "contact.json",
        "switch.json",
        "transition.json",
        "comparison.gif",
        "scores.csv",
    ):
        with pytest.raises(ValueError, match="Changed evidence"):
            review.render(dict(files, **{name: files[name] + b" "}))
    summary = json.loads(files["summary.json"])
    assert summary["template_sha256"] == sha(review.TEMPLATE)
    assert not summary["promote"]


def test_archive_score_reconciliation():
    from tools.archive_accord import match_scores

    ref = dict(
        actor="accord_s1",
        case="a",
        ticks=6,
        passed=False,
        clean_pass=False,
        fall=True,
        stop=False,
        wall=True,
        pit=False,
        **{key: "test" for key in ev.HASHES.values()},
    )
    row = {k: str(v) for k, v in ref.items()}
    match_scores([row], [ref])
    for corrupted in (
        [],
        [row, row],
        [dict(row, fall="False")],
        [dict(row, pose_sha256="bad")],
    ):
        with pytest.raises(ValueError):
            match_scores(corrupted, [ref])
