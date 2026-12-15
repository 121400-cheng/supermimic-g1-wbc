"""Matched chapter selection and packet attribution without rendering."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools import tempo_demo as demo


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
                passed = (seed == "s1" and arm == "tempo") or (
                    seed == "s2" and arm != "tempo"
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


def test_pairing_and_selection():
    cases, rows = trials()
    choices = demo.candidates(rows[::-1], cases[::-1])
    assert len(choices) == 30
    known = [dict(case=demo.FIRST[0], seed=demo.FIRST[1])]
    for seed in demo.SEEDS:
        second = ("gap2_both", seed)
        a, b = demo.choose(choices, known, second)
        assert [a, b] == demo.choose(choices[::-1], known, second)
        assert b["delta_pass"] == (1 if seed == "s1" else -1)
        assert demo.title(b) == (
            "仅 Tempo 通过" if seed == "s1" else "Landing 与 Guard 通过"
        )
    with pytest.raises(ValueError):
        demo.choose(choices, known, demo.FIRST)
    with pytest.raises(ValueError):
        demo.choose(choices, known * 2, second)
    for changed in (
        rows[:-1],
        rows + [rows[0]],
        [dict(rows[0], speed_cm_s=99)] + rows[1:],
    ):
        with pytest.raises(ValueError):
            demo.candidates(changed, cases)
    with pytest.raises(ValueError, match="Incomplete course"):
        demo.candidates(rows, cases[1:])


def telemetry():
    def table(keys):
        return np.zeros(6, dtype=[(k, "f8") for k in keys.split()])

    data = table(
        "packet_seq policy_seq applied_seq stop send_age_us left_wall right_wall"
    )
    diag = table(
        "tick seq phase hit cut bias adaptive trigger near enabled long_l long_r stage ff skip locked long_hit waist stance gate actuator_ms used_ms preview retry hazard compensated fore_mm constrained ordinal held drift_mm tilt_rad"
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
    diag["gate"][0] = 1
    diag["compensated"] = 1
    diag["ordinal"] = 1
    return data, diag


def test_sender_pulse_is_distinct_from_packet_receipt():
    data, diag = telemetry()
    events = demo.events(data, diag, "landing")
    assert events[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert events[:, 3].tolist() == [0, 0, 0, 1, 0, 0]
    assert not events[:, 1].any()
    diag["bias"][[0, 2, 4]] = 0.005
    diag["trigger"] = diag["adaptive"]
    diag["gate"][0] = 1
    # Packet #1 is held twice, #3 lost and #5 sent into a stop.
    assert demo.events(data, diag, "guard")[:, 1].tolist() == [0, 1, 1, 0, 0, 0]
    diag["stance"][[0, 2, 4]] = 0.017
    diag["waist"][1] = 0.002
    assert not demo.events(data, diag, "landing")[:, 4].any()
    diag["stance"] = diag["waist"] = 0
    diag["ff"][1] = 0.001
    assert demo.events(data, diag, "guard")[:, 2].sum() == 1
    assert demo.events(data, diag, "landing")[:, 2].tolist() == [0, 0, 0, 1, 0, 0]
    diag["enabled"][2] = 0
    with pytest.raises(ValueError, match="Inactive"):
        demo.events(data, diag, "landing")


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
            demo.events(data, wrong, "landing")
    diag["gate"][0] = 1
    data["send_age_us"][2] = 0
    with pytest.raises(ValueError, match="source mismatch"):
        demo.events(data, diag, "guard")


def test_published_selection_and_receipt_times():
    folder = Path("review/g1-tempo")
    path = folder / "demo.json"
    if not path.exists():
        pytest.skip("Tempo GIF not generated")
    data = json.loads(path.read_bytes())
    for k, h in data["scripts"].items():
        assert demo.sha(Path("tools") / k) == h
    assert data["files"]["comparison.gif"] == demo.sha(folder / "comparison.gif")
    assert data["verification"]["max_rgb_mae_255"] < 8
    assert data["frames"] == sum(c["frames"] for c in data["chapters"])
    assert [c["selection"] for c in data["chapters"]] == demo.choose(
        data["candidates"], data["regressions"], data["second"]
    )
    assert len(data["candidates"]) == 50
    assert data["second"] == ["gap218_offset114_v81_primary", "s1"]
    assert [c["selection"]["passed"] for c in data["chapters"]] == [
        [False, True, True],
        [True, False, False],
    ]
    assert [r["wall_ms"] for r in data["episodes"]] == [296, 40, 40, 54, 336, 332]
    assert len(data["regressions"]) == 16
    for i, role in enumerate(demo.ROLES):
        for key, value in data["all_holdout_gaps"][role].items():
            assert value == sum(r[key][i] for r in data["candidates"])
    assert len(data["episodes"]) == 6
    root = Path("runs/g1_tempo/eval")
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
        if r["actor"] == "tempo_s1":
            held = [float(row["ff"]) for row in diag if row["held"] == "1"]
            limited = [float(row["ff"]) for row in diag if row["constrained"] == "1"]
            assert max(held) > 3.76
            assert max(limited) == pytest.approx(3.76)
            assert r["peak_received_ff_nm"] == pytest.approx(max(held))
        warnings = [k * 2 for k, row in enumerate(diag) if int(row["trigger"]) >= 0]
        walls, biases, feeds = [], [], []
        retry = [k * 2 for k, row in enumerate(diag) if int(row["retry"]) == 1]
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
                retry=bool(int(row["retry"])),
                compensated=bool(int(row["compensated"])),
                fore_mm=float(row["fore_mm"]),
                held=bool(int(row["held"])),
                constrained=bool(int(row["constrained"])),
                progress=float(row["progress"]),
                dx900_m=float(row["dx900"]),
                vx600_mps=float(row["vx600"]),
                hazard=float(row["hazard"]),
                bus_ms=float(row["used_ms"]),
            )
            for k, row in enumerate(diag)
            if int(row["trigger"]) >= 0 and int(row["skip"]) == 0
        ]
        assert retry == r["retry_ms"]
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
            ("retry", retry),
        ):
            assert r["event_first_ms"][key] == (ts[0] if ts else None)


def test_hold_is_for_first_rearward_plan_only():
    data, diag = telemetry()
    diag["constrained"] = 1
    diag["hazard"][0] = 0.3
    diag["fore_mm"][0] = -0.1
    with pytest.raises(ValueError, match="first hold"):
        demo.events(data, diag, "tempo")
    diag["held"] = 1
    diag["constrained"] = diag["compensated"] = 0
    diag["trigger"][3] = diag["adaptive"][3] = 0
    diag["gate"][3] = 1
    diag["ordinal"][3:] = 2
    with pytest.raises(ValueError, match="drive selection"):
        demo.events(data, diag, "tempo")
    diag["held"][3:] = 0
    diag["constrained"][3:] = diag["compensated"][3:] = 1
    assert demo.events(data, diag, "tempo")[:, 0].sum() == 2


def test_physical_contact_plotted_at_tick_end():
    data, diag = telemetry()
    events = demo.events(data, diag, "landing")
    assert demo.bins(events, 6, 0, 6).tolist() == [0]
    assert demo.bins(events, 3, 3, 6).size == 0
    assert demo.bins(events, 4, 3, 6).tolist() == [4 * demo.WIDTH // 6]
    events[5, 3] = True
    assert demo.bins(events, 6, 3, 6)[-1] == demo.WIDTH - 1


def test_compensation_and_retry_gate():
    data, diag = telemetry()
    diag["gate"][0] = 2
    with pytest.raises(ValueError, match="trigger"):
        demo.events(data, diag, "landing")
    diag["retry"][0] = 1
    assert demo.events(data, diag, "landing")[0, 4]
    diag["compensated"] = 0
    with pytest.raises(ValueError, match="compensation"):
        demo.events(data, diag, "landing")
    diag["gate"][0] = 3
    with pytest.raises(ValueError, match="recovery"):
        demo.events(data, diag, "landing")
