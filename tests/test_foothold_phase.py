"""500 Hz support-phase diagnostics use strictly precontact telemetry."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools import foothold_phase as phase

GAPS = np.array([[1.0, 1.25], [2.0, 2.3]])


def recording(n=150):
    fields = ["t", "stop", "survived"] + [s + "_" + f for s in phase.SIDES for f in phase.FIELDS]
    d = np.zeros(n, dtype=[(k, "f8") for k in fields])
    d["t"] = (np.arange(n) + 1) * 0.002
    d["survived"] = 1
    d["left_ankle_x"] = 1.1
    d["right_ankle_x"] = 2.1
    d["left_sole_z"] = -0.05
    return d


def support(d, side, begin, end):
    d[side + "_support"][begin:end] = 1
    d[side + "_support_fz"][begin:end] = 100
    d[side + "_support_x"][begin:end] = 1.0


def test_event_time_and_later_samples_cannot_change_features():
    d = recording()
    d["left_wall"][100:] = 1
    d["left_ankle_x"] = 0.66 + 2.4 * d["t"]
    d["left_sole_z"] = 0.18 - d["t"]
    first = phase.diagnose(d, GAPS)
    assert first["t_wall_s"] == pytest.approx(0.202)
    assert first["first_feet"] == ["left"]
    pre = first["rows"][-1]
    assert pre["t_sample_s"] == pytest.approx(0.2)
    assert pre["vx_m_s"] == pytest.approx(2.4)
    assert pre["vz_m_s"] == pytest.approx(-1.0)
    assert pre["fast_descending"] and pre["inside"] and pre["low"]
    assert pre["from_near_mm"] == pytest.approx(140.0)
    assert pre["to_far_mm"] == pytest.approx(110.0)
    assert pre["support_x_m"] is None
    d["left_ankle_x"][100:] += 3
    d["left_sole_z"][100:] += 4
    support(d, "left", 100, None)
    assert phase.diagnose(d, GAPS)["rows"] == first["rows"]
    d["left_sole_z"][91:] += 6
    assert phase.diagnose(d, GAPS)["rows"][:-1] == first["rows"][:-1]


def test_support_centroid_may_be_opposite_the_nearest_ankle_edge():
    rows = [dict(course="fixture", gap=1, nearest="near", support_x_m=x) for x in (None, 1.2504)]
    result = phase.support_edges(rows, {"fixture": dict(gaps_m=GAPS.tolist())})
    assert result["far"] == result["feet"] == result["differs_from_ankle"] == 1
    assert result["max_mm"] == pytest.approx(0.4)
    assert phase.support_edges([], {})["max_mm"] is None


@pytest.mark.parametrize(
    ("ticks", "label"), [(10, "sparse"), (11, "mixed"), (29, "mixed"), (30, "loaded")]
)
def test_inclusive_support_thresholds_and_alignment(ticks, label):
    d = recording()
    support(d, "left", 100 - ticks, 100)
    d["left_wall"][100] = 1
    f = phase.diagnose(d, GAPS)["rows"][-1]
    assert f["phase"] == label and f["support_ticks"] == ticks
    assert f["last_change"] == "on" and f["last_change_ms"] == 2 * (ticks - 1)
    assert f["mean_support_fz_N"] == pytest.approx(100 * ticks / 40)
    assert f["transitions"] == 1


def test_ties_and_short_prefix_have_no_fake_window():
    d = recording()
    d["left_wall"][45] = d["right_wall"][45] = 1
    r = phase.diagnose(d, GAPS)
    assert r["first_feet"] == ["left", "right"]
    assert [(f["side"], f["lead_ms"]) for f in r["rows"]] == [("left", 2), ("right", 2)]
    d["left_wall"][0] = 1
    assert phase.diagnose(d, GAPS)["rows"] == []


def test_outcome_window_excludes_hit_tick_and_competing_events():
    d = recording()
    d["left_wall"][49] = 1
    r = phase.diagnose(d, GAPS)
    # Samples at 20,40 ms are negative. 60 and 80 ms precede the hit at 100 ms.
    assert r["exposure"] == dict(
        low_hit=2, low_clear=2, low_censored=0, other_hit=0, other_clear=2, other_censored=2
    )
    d["stop"][47] = 1
    r = phase.diagnose(d, GAPS)
    assert not r["wall"] and r["first_feet"] == []
    assert r["exposure"]["low_hit"] == 0 and r["exposure"]["low_censored"] == 2


def test_reject_ambiguous_clock_geometry_or_support():
    d = recording()
    with pytest.raises(ValueError, match="ordered"):
        phase.diagnose(d, GAPS[::-1])
    d["t"][10] += 0.002
    with pytest.raises(ValueError, match="500 Hz"):
        phase.diagnose(d, GAPS)
    d = recording()
    d["right_support"][0] = 1
    with pytest.raises(ValueError, match="Support"):
        phase.diagnose(d, GAPS)


def test_new_actor_and_profiles_follow_frozen_cases_and_verify_hashes(tmp_path):
    scene = tmp_path / "deck.mjb"
    scene.write_bytes(b"fixture")
    d = recording()
    d["right_wall"][90] = 1
    source = tmp_path / "trace.csv"
    np.savetxt(source, d, delimiter=",", header=",".join(d.dtype.names), comments="")
    cases = [
        dict(case=p, scene="gap", course="deck", profile=p)
        for p in ("clean", "fixed", "combined", "wait")
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        json.dumps(
            dict(
                protocol=dict(primary=["clean", "fixed", "combined"], physics_hz=500, cases=cases),
                scenes=dict(deck=dict(sha256=phase.sha(scene), gaps_m=GAPS.tolist())),
            )
        )
    )
    rows = [
        dict(
            **case,
            actor="contact_s2",
            ticks=len(d),
            csv=source.name,
            csv_sha256=phase.sha(source),
            pit=False,
            wall=True,
            passed=True,
            clean_pass=False,
            fall=False,
            stop=False,
        )
        for case in cases
    ]
    (tmp_path / "summary.json").write_text(
        json.dumps(
            dict(
                complete=True, matrix_sha256=phase.sha(matrix), models={"contact_s2": {}}, episodes=rows
            )
        )
    )
    result = phase.run(tmp_path, tmp_path / "out")
    assert result["groups"]["contact"]["episodes"] == 3
    with pytest.raises(FileExistsError):
        phase.run(tmp_path, tmp_path / "out")
    source.write_text("changed")
    with pytest.raises(ValueError, match="Source hash"):
        phase.run(tmp_path, tmp_path / "other")


def test_archived_event_counts_and_times_are_recoverable():
    root = Path(__file__).resolve().parents[1] / "review/g1-foothold-phase"
    report = json.loads((root / "summary.json").read_bytes())
    with (root / "events.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert float(row["t_wall_s"]) - float(row["t_sample_s"]) == pytest.approx(
            int(row["lead_ms"]) / 1000.0
        )
    for name, group in report["groups"].items():
        feet = [row for row in rows if row["group"] == name and row["lead_ms"] == "2"]
        assert len(feet) == group["leads"]["2"]["feet"]
        assert sum(row["inside"] == "True" for row in feet) == group["leads"]["2"]["inside"]
        for label in phase.PHASES:
            assert sum(row["phase"] == label for row in feet) == group["phases"][label]["feet"]
