"""Matched chapter selection and packet attribution without rendering."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools import anchor_demo as demo


def trials():
    cases = [
        dict(
            case=f"gap{i}_{p}",
            course=f"gap{i}",
            scene="gap",
            speed_cm_s=80 + i,
            group=p,
            profile="clean" if p == "clean" else "combined",
        )
        for i in range(3)
        for p in demo.PROFILES
    ]
    rows = []
    for c in cases:
        for seed in demo.SEEDS:
            for arm in demo.ROLES:
                passed = (seed == "s1" and arm == "anchor") or (
                    seed == "s2" and arm != "anchor"
                )
                rows.append(
                    dict(
                        c,
                        actor=arm + "_" + seed,
                        passed=passed,
                        clean_pass=False,
                        wall=True,
                        pit=False,
                        stop=False,
                        fall=not passed,
                    )
                )
    return cases, rows


def test_pairing_and_fallback():
    cases, rows = trials()
    choices = demo.candidates(rows[::-1], cases[::-1])
    a, b = demo.choose(choices)
    assert [a, b] == demo.choose(choices[::-1])
    assert a["delta_pass"] == 1 and b["delta_pass"] == -1
    assert a["profile"] == b["profile"] == "both"
    assert demo.title(a) == "仅 Anchor 通过"
    assert demo.title(b) == "Tide 与 Confirm 通过"
    assert len(choices) == 36
    for r in rows:
        if r["group"] in ("primary", "dynamic", "noise", "clean") and r[
            "actor"
        ].endswith("_s2"):
            r.update(passed=True, fall=False)
    _, b = demo.choose(demo.candidates(rows, cases))
    assert b["delta_pass"] == -1 and b["profile"] in ("jitter", "both")
    for changed in (
        rows[:-1],
        rows + [rows[0]],
        [dict(rows[0], speed_cm_s=99)] + rows[1:],
    ):
        with pytest.raises(ValueError):
            demo.candidates(changed, cases)
    with pytest.raises(ValueError, match="Incomplete course"):
        demo.candidates(rows, cases[1:])


def test_pair_choice_uses_tide_reference_and_keeps_failure():
    cases, rows = trials()
    for row in rows:
        if row["actor"].startswith("confirm_"):
            row["passed"] = not row["passed"]
            row["fall"] = not row["passed"]
    choices = demo.candidates(rows, cases)
    for item in choices:
        assert item["delta_pass"] == item["passed"][2] - item["passed"][0]
        assert item["delta_pass"] != item["passed"][2] - item["passed"][1]
        item["adjusted_plans"] = int(item["profile"] == "jitter")
    gain, loss = demo.choose(choices)
    assert gain["profile"] == loss["profile"] == "jitter"
    assert gain["delta_pass"] == 1 and loss["delta_pass"] == -1


def telemetry():
    def table(keys):
        return np.zeros(6, dtype=[(k, "f8") for k in keys.split()])

    data = table(
        "packet_seq policy_seq applied_seq stop send_age_us left_wall right_wall"
    )
    diag = table(
        "tick seq phase hit cut bias adaptive trigger near enabled long_l long_r stage ff skip locked long_hit waist stance gate actuator_ms used_ms preview"
    )
    data["policy_seq"] = diag["seq"] = 1
    data["packet_seq"] = [0, 1, 1, 2, 4, 5]
    data["send_age_us"] = [0, 2000, 4000, 4000, 2000, 2000]
    data["applied_seq"][1:] = 1
    data["right_wall"][3] = 1
    data["stop"][-1] = 1
    diag["tick"] = np.arange(6)
    diag["hit"] = -1
    diag["near"] = diag["enabled"] = 1
    diag["trigger"] = -1
    diag["stage"] = 1
    diag["adaptive"] = -1
    diag["adaptive"][0] = 1
    diag["trigger"] = diag["adaptive"]
    diag["long_hit"] = diag["preview"] = -1
    diag["actuator_ms"] = diag["used_ms"] = 8
    return data, diag


def test_sender_pulse_is_distinct_from_packet_receipt():
    data, diag = telemetry()
    events = demo.events(data, diag, "tide")
    assert events[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert events[:, 3].tolist() == [0, 0, 0, 1, 0, 0]
    assert not events[:, 1].any()
    diag["bias"][[0, 2, 4]] = 0.005
    diag["trigger"] = diag["adaptive"]
    diag["gate"][0] = 1
    # Packet #1 is held twice, #3 lost and #5 sent into a stop.
    assert demo.events(data, diag, "confirm")[:, 1].tolist() == [0, 1, 1, 0, 0, 0]
    diag["stance"][[0, 2, 4]] = 0.017
    diag["waist"][1] = 0.002
    with pytest.raises(ValueError, match="support"):
        demo.events(data, diag, "tide")
    assert not demo.events(data, diag, "anchor")[:, 4].any()
    diag["stance"] = diag["waist"] = 0
    diag["ff"][1] = 0.001
    assert demo.events(data, diag, "confirm")[:, 2].sum() == 1
    diag["gate"][0] = 0
    assert demo.events(data, diag, "tide")[:, 2].tolist() == [0, 0, 0, 1, 0, 0]
    diag["enabled"][2] = 0
    with pytest.raises(ValueError, match="Inactive"):
        demo.events(data, diag, "tide")


def test_invalid_clocks_and_bounds():
    data, diag = telemetry()
    diag["trigger"] = diag["adaptive"]
    for k, v in (
        ("adaptive", 3),
        ("ff", 4.1),
        ("stage", 4),
        ("near", 2),
        ("long_r", -1),
        ("bias", 0.056),
        ("skip", 5),
    ):
        wrong = diag.copy()
        wrong[k][2] = v
        with pytest.raises(ValueError):
            demo.events(data, wrong, "tide")
    diag["gate"][0] = 1
    data["send_age_us"][2] = 0
    with pytest.raises(ValueError, match="source mismatch"):
        demo.events(data, diag, "confirm")


def test_published_selection_and_receipt_times():
    folder = Path("review/g1-anchor")
    path = folder / "demo.json"
    if not path.exists():
        pytest.skip("Anchor GIF not generated")
    data = json.loads(path.read_bytes())
    for k, h in data["scripts"].items():
        assert demo.sha(Path("tools") / k) == h
    assert data["files"]["comparison.gif"] == demo.sha(folder / "comparison.gif")
    assert data["verification"]["max_rgb_mae_255"] < 8
    assert data["frames"] == sum(c["frames"] for c in data["chapters"])
    assert [c["selection"] for c in data["chapters"]] == demo.choose(data["candidates"])
    assert len(data["candidates"]) == 60
    assert len(data["episodes"]) == 6
    root = Path("runs/g1_anchor/eval")
    if not (root / "summary.json").exists():
        return
    for key in ("matrix", "summary"):
        assert demo.sha(root / (key + ".json")) == data[key + "_sha256"]
    # Independently reconstruct receipt time from packet age, without using packet_seq.
    for r in data["episodes"]:
        with (root / r["diag"]).open() as f:
            diag = list(csv.DictReader(f))
        with (root / r["csv"]).open() as f:
            physical = list(csv.DictReader(f))
        assert len(physical) == len(diag) == r["ticks"]
        warnings = [k * 2 for k, row in enumerate(diag) if int(row["trigger"]) >= 0]
        walls, biases, feeds = [], [], []
        preview = [k * 2 for k, row in enumerate(diag) if int(row["preview"]) == 0]
        for k, row in enumerate(physical):
            if int(row["left_wall"]) or int(row["right_wall"]):
                walls.append(2 * (k + 1))
            if not int(row["applied_seq"]) or int(row["stop"]):
                continue
            age, rem = divmod(int(row["send_age_us"]), 2000)
            assert not rem and 0 <= age <= k
            assert row["applied_seq"] == diag[k - age]["seq"]
            if float(diag[k - age]["bias"]) > 1e-6:
                biases.append(2 * k)
            if float(diag[k - age]["ff"]) > 1e-6:
                feeds.append(2 * k)
        assert [2 * k for k, row in enumerate(diag) if int(row["skip"]) == 5] == r[
            "blocked_ms"
        ]
        expected = [
            dict(
                sent_ms=2 * k,
                difference_mrad=1000 * float(row["second"]),
                eta_ms=float(row["chosen_eta"]),
                confirm_ms=int(row["prime_age"]),
                bus_ms=float(row["used_ms"]),
            )
            for k, row in enumerate(diag)
            if int(row["trigger"]) >= 0 and int(row["skip"]) == 0
        ]
        assert preview == r["preview_ms"]
        assert r["planned_knots"] == expected
        assert warnings == r["warning_ms"]
        assert 2 * len(walls) == r["wall_ms"]
        assert 2 * len(feeds) == r["ff_ms"]
        assert 2 * len(biases) == r["bias_ms"]
        for key, ts in (
            ("warning", warnings),
            ("bias", biases),
            ("ff", feeds),
            ("wall", walls),
            ("preview", preview),
        ):
            assert r["event_first_ms"][key] == (ts[0] if ts else None)


def test_skip_five_requires_trigger_and_lock():
    data, diag = telemetry()
    diag["trigger"] = diag["adaptive"]
    diag["skip"][0] = 5
    diag["stage"][0] = 0
    with pytest.raises(ValueError, match="same-lip"):
        demo.events(data, diag, "tide")
    diag["locked"][0] = 1
    assert demo.events(data, diag, "tide")[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    diag["gate"][0] = 1
    assert not demo.events(data, diag, "confirm")[0, 4]
    diag["gate"][0] = 0
    diag["locked"][3] = 1
    diag["skip"][3] = 5
    with pytest.raises(ValueError, match="same-lip"):
        demo.events(data, diag, "tide")


def test_physical_contact_plotted_at_tick_end():
    data, diag = telemetry()
    events = demo.events(data, diag, "tide")
    assert demo.bins(events, 6, 0, 6).tolist() == [0]
    assert demo.bins(events, 3, 3, 6).size == 0
    assert demo.bins(events, 4, 3, 6).tolist() == [4 * demo.WIDTH // 6]
    events[5, 3] = True
    assert demo.bins(events, 6, 3, 6)[-1] == demo.WIDTH - 1


def test_preview_gate_and_preparation():
    data, diag = telemetry()
    diag["preview"][2] = 0
    diag["long_hit"][2] = 0
    diag["gate"][0] = 1
    diag["gate"][3] = 2
    diag["adaptive"][3] = 0
    assert demo.events(data, diag, "confirm")[:, 4].tolist() == [0, 0, 1, 0, 0, 0]
    diag["used_ms"][0] = 10
    with pytest.raises(ValueError, match="adaptation"):
        demo.events(data, diag, "confirm")
    assert demo.events(data, diag, "anchor")[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    diag["trigger"][3] = 0
    with pytest.raises(ValueError, match="trigger"):
        demo.events(data, diag, "anchor")
