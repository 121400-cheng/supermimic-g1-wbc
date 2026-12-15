"""Matched chapter selection and packet attribution without rendering."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools import accord_demo as demo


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
                passed = (seed == "s1" and arm == "accord") or (
                    seed == "s2" and arm != "accord"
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
    a, b = demo.choose(choices)
    assert (a, b) == demo.choose(choices[::-1])
    assert a["delta_pass"] == 1 and b["delta_pass"] == -1
    assert demo.title(a) == "仅 Accord 通过"
    assert demo.title(b) == "Release 与 Paired 通过"
    assert a["course"] == b["course"]
    with pytest.raises(ValueError):
        demo.choose([a])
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
        "tick seq phase hit cut bias adaptive trigger near enabled long_l long_r stage ff skip locked long_hit waist stance gate actuator_ms used_ms preview retry hazard compensated fore_mm constrained ordinal held drift_mm tilt_rad mix feasible tested variant search packet arrival_ms fresh receiving in_h in_k in_a send_h send_k send_a out_h out_k out_a raw_h raw_k raw_a txActive newRx use_rx riskOn wrenchOn shadowValid ends installOn firstPlan leg cmdH cmdK cmdA installedH installedK installedA"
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
    diag["mix"] = 1
    diag["search"] = 2
    diag["packet"] = data["packet_seq"]
    diag["arrival_ms"] = data["send_age_us"] * 0.001
    diag["fresh"] = np.diff(data["packet_seq"], prepend=0) > 0
    diag["use_rx"] = diag["firstPlan"] = diag["wrenchOn"] = 1
    diag["receiving"][1:] = 1
    return data, diag


def test_sender_pulse_is_distinct_from_packet_receipt():
    data, diag = telemetry()
    events = demo.events(data, diag, "release")
    assert events[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert events[:, 3].tolist() == [0, 0, 0, 1, 0, 0]
    assert not events[:, 1].any()
    diag["bias"][[0, 2, 4]] = 0.005
    diag["trigger"] = diag["adaptive"]
    diag["gate"][0] = 1
    # Packet #1 is held twice, #3 lost and #5 sent into a stop.
    assert demo.events(data, diag, "release")[:, 1].tolist() == [0, 1, 1, 0, 0, 0]
    diag["stance"][[0, 2, 4]] = 0.017
    diag["waist"][1] = 0.002
    assert not demo.events(data, diag, "release")[:, 4].any()
    diag["stance"] = diag["waist"] = 0
    diag["ff"][1] = diag["raw_k"][1] = diag["send_k"][1] = diag["in_k"][3] = diag[
        "out_k"
    ][3] = 0.001
    assert demo.events(data, diag, "release")[:, 2].sum() == 1
    assert demo.events(data, diag, "release")[:, 2].tolist() == [0, 0, 0, 1, 0, 0]
    diag["enabled"][2] = 0
    with pytest.raises(ValueError, match="Inactive"):
        demo.events(data, diag, "release")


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
            demo.events(data, wrong, "release")
    diag["gate"][0] = 1
    data["send_age_us"][2] = 0
    with pytest.raises(ValueError, match="source mismatch"):
        demo.events(data, diag, "release")


def test_published_selection_and_receipt_times():
    folder = Path("review/g1-accord")
    path = folder / "demo.json"
    if not path.exists():
        pytest.skip("Accord GIF not generated")
    data = json.loads(path.read_bytes())
    for k, h in data["scripts"].items():
        assert demo.sha(Path("tools") / k) == h
    assert data["files"]["comparison.gif"] == demo.sha(folder / "comparison.gif")
    assert data["verification"]["max_rgb_mae_255"] < 8
    assert data["frames"] == sum(c["frames"] for c in data["chapters"])
    assert [c["selection"] for c in data["chapters"]] == list(
        demo.choose(data["candidates"])
    )
    assert len(data["candidates"]) == 50
    assert [chapter["title"] for chapter in data["chapters"]] == [
        demo.title(chapter["selection"]) for chapter in data["chapters"]
    ]
    assert len(set(map(tuple, data["matches"]))) == 2
    assert data["roles"] == list(demo.ROLES)
    assert data["matches"] == [
        ["gap231_offset106_v80_dynamic", "s1"],
        ["gap231_offset106_v80_primary", "s1"],
    ]
    assert [chapter["selection"]["passed"][:2] for chapter in data["chapters"]] == [
        [False, True],
        [True, False],
    ]
    assert len(data["regressions"]) == 26
    for i, role in enumerate(demo.ROLES):
        for key, value in data["all_holdout_gaps"][role].items():
            assert value == sum(r[key][i] for r in data["candidates"])
    assert len(data["episodes"]) == 6
    for j, c in enumerate(data["chapters"]):
        release, paired, accord = data["episodes"][3 * j : 3 * j + 3]
        assert (
            c["paired_accord_pose_equal"]
            and paired["pose_sha256"] == accord["pose_sha256"]
        )
        assert paired["knee_installed_rmse_mrad"] == accord["knee_installed_rmse_mrad"]
        assert [release["passed"], paired["passed"], accord["passed"]] == c[
            "selection"
        ]["passed"]
    root = Path("/tmp/g1_accord/eval")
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
        shaped = [
            k * 2
            for k, row in enumerate(diag)
            if any(
                abs(float(row["raw_" + j]) - float(row["send_" + j])) > 1e-6
                for j in "hka"
            )
        ]
        pose = np.fromfile(root / r["pose"], dtype="<f8").reshape(-1, 37)
        knee = []
        total_reduction = []
        installed = np.zeros((len(physical), 2, 3))
        changed = []
        peaks = []
        warnings = [k * 2 for k, row in enumerate(diag) if int(row["trigger"]) >= 0]
        walls, biases, feeds = [], [], []
        for k, row in enumerate(physical):
            if int(row["left_wall"]) or int(row["right_wall"]):
                walls.append(2 * (k + 1))
            if not int(row["applied_seq"]) or int(row["stop"]):
                continue
            age, rem = divmod(int(row["send_age_us"]), 2000)
            assert not rem and 0 <= age <= k
            assert row["applied_seq"] == diag[k - age]["seq"]
            if int(diag[k]["receiving"]):
                arm = int(diag[k - age]["leg"])
                target = float(diag[k - age]["cmdK"])
                assert target == float(diag[k]["installedK"])
                knee.append((pose[k + 1, 11 + arm * 6] - target) * 1000)
            if float(diag[k - age]["bias"]) > 1e-6:
                biases.append(2 * k)
            sent = np.array([float(diag[k - age]["send_" + j]) for j in "hka"])
            actual = np.array([float(diag[k]["out_" + j]) for j in "hka"])
            if actual.any():
                side = int(diag[k - age]["leg"])
                assert side in (0, 1)
                installed[k, side] = actual
            raw = np.array([float(diag[k - age]["raw_" + j]) for j in "hka"])
            total_reduction.append(np.max(abs(actual - raw)))
            assert np.all(np.abs(sent) <= np.abs(raw) + 1.0e-6) and np.all(
                sent * raw >= 0
            )
            peaks.append(np.max(np.abs(actual)))
            assert np.all(np.abs(actual) <= np.abs(sent) + 1.0e-6) and np.all(
                actual * sent >= 0
            )
            if np.max(np.abs(actual - sent)) > 1e-6:
                changed.append(2 * k)
            if peaks[-1] > 1.0e-6:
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
                variant=int(row["variant"]),
                tested=int(row["tested"]),
                feasible=int(row["feasible"]),
                mix=float(row["mix"]),
                rise_ms=float(row["rise"]),
                clearance_mm=float(row["chosenZ"]),
                progress=float(row["progress"]),
                dx900_m=float(row["dx900"]),
                vx600_mps=float(row["vx600"]),
                hazard=float(row["hazard"]),
                bus_ms=float(row["used_ms"]),
                pelvis_prediction_mm=float(row["shadowLift"])
                if int(row["shadowValid"])
                else None,
                predicted_support_utilization=float(row["shadowRatio"])
                if int(row["shadowValid"])
                else None,
                install_on=bool(int(row["installOn"])),
                dual=bool(int(row["ends"])),
                predicted_knee_nm=float(row["predictedK"])
                if int(row["installOn"])
                else None,
                install_veto=int(row["installVeto"]),
                wrench_veto=int(row["wrenchVeto"]),
                height_veto=int(row["heightVeto"]),
            )
            for k, row in enumerate(diag)
            if int(row["trigger"]) >= 0 and int(row["skip"]) == 0
        ]
        assert len(changed) * 2 == r["changed_ms"]
        assert r["peak_received_ff_nm"] == pytest.approx(max(peaks))
        assert len(shaped) * 2 == r["shaped_ms"]
        assert r["installed_step_nm"] == pytest.approx(
            abs(np.diff(installed, axis=0, prepend=0.0)).max()
        )
        assert r["max_total_reduction_nm"] == pytest.approx(max(total_reduction))
        assert len(knee) == r["received_ticks"]
        assert np.linalg.norm(knee) / np.sqrt(len(knee)) == pytest.approx(
            r["knee_installed_rmse_mrad"]
        )
        assert np.linalg.norm(knee[:80]) / np.sqrt(80) == pytest.approx(
            r["knee_window_160ms_mrad"]
        )
        if r["actor"].startswith("release_"):
            assert not shaped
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
            ("changed", changed),
            ("shaped", shaped),
        ):
            assert r["event_first_ms"][key] == (ts[0] if ts else None)


def test_receiver_uses_real_post_limit_torque_and_holds():
    data, d = telemetry()
    d["receiving"][1:] = 1
    d["newRx"] = d["txActive"] = d["wrenchOn"] = 1
    d["installOn"] = d["ends"] = 1
    d["raw_k"][0] = 1.3
    d["ff"][0] = d["send_k"][0] = d["in_k"][1:3] = 1.0
    d["out_k"][1:3] = [0.95, 0.0]
    marks = demo.events(data, d, "accord")
    assert marks[:, 2].tolist() == [0, 1, 0, 0, 0, 0]
    assert marks[:, 4].tolist() == [0, 1, 1, 0, 0, 0]
    assert marks[:, 5].tolist() == [1, 0, 0, 0, 0, 0]
    for invalid in (-0.05, 1.1):
        d["out_k"][1] = invalid
        with pytest.raises(ValueError, match="authority"):
            demo.events(data, d, "accord")
    d["packet"][2] = 0
    with pytest.raises(ValueError, match="packet"):
        demo.events(data, d, "accord")


def test_physical_contact_plotted_at_tick_end():
    data, diag = telemetry()
    events = demo.events(data, diag, "release")
    assert demo.bins(events, 6, 0, 6).tolist() == [0]
    assert demo.bins(events, 3, 3, 6).size == 0
    assert demo.bins(events, 4, 3, 6).tolist() == [4 * demo.WIDTH // 6]
    events[5, 3] = True
    assert demo.bins(events, 6, 3, 6)[-1] == demo.WIDTH - 1


def test_phase_reversal_distinguishes_switching_legs():
    tau = np.array(
        [[1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(
        demo.joint_steps(tau, np.array([0, 0, 0, -1])), [1.0, 3.0, 1.0, 1.0]
    )
    np.testing.assert_array_equal(
        demo.joint_steps(tau, np.array([0, 1, 1, -1])), [1.0, 2.0, 1.0, 1.0]
    )
    with pytest.raises(ValueError, match="side"):
        demo.joint_steps(tau, np.array([-1, 1, 1, -1]))


def test_compensation_and_retry_gate():
    data, diag = telemetry()
    diag["gate"][0] = 2
    with pytest.raises(ValueError, match="trigger"):
        demo.events(data, diag, "release")
    diag["retry"][0] = 1
    assert demo.events(data, diag, "release")[0, 0]
    diag["compensated"] = 0
    with pytest.raises(ValueError, match="compensation"):
        demo.events(data, diag, "release")
    diag["gate"][0] = 3
    with pytest.raises(ValueError, match="recovery"):
        demo.events(data, diag, "release")


def test_sender_authority_and_skipped_packets():
    data, d = telemetry()
    d["raw_k"][2] = 1.1
    d["ff"][2] = d["send_k"][2] = 0.8
    d["txActive"] = d["newRx"] = d["wrenchOn"] = 1
    d["installOn"] = d["ends"] = 1
    marks = demo.events(data, d, "accord")
    assert marks[:, 5].sum() == 1 and marks[2, 5]
    assert not marks[:, 2].any() and not marks[:, 4].any()
    for bad in (-1.2, 0.79, 4.1):
        d["raw_k"][2] = bad
        with pytest.raises(ValueError, match="authority"):
            demo.events(data, d, "accord")
    d["raw_k"][2] = 1.1
    d["txActive"][2] = 0
    with pytest.raises(ValueError, match="sender"):
        demo.events(data, d, "accord")


def test_forecast_and_pose_sampling():
    data, d = telemetry()
    d["txActive"] = d["newRx"] = d["wrenchOn"] = 1
    d["variant"][0] = 45
    d["tested"][0] = 21
    d["installOn"] = d["ends"] = 1
    assert demo.events(data, d, "accord")[0, 0]
    with pytest.raises(ValueError, match="configuration"):
        demo.events(data, d, "paired")
    d["shadowValid"][0] = 3
    with pytest.raises(ValueError, match="configuration"):
        demo.events(data, d, "accord")


def test_installed_knee_uses_post_step_pose_and_received_side():
    _, d = telemetry()
    d["cmdK"] = [0.103, 0.2, 0.3, 0.4, 0.5, 0.6]
    d["installedK"] = [0, 0.103, 0.103, 0.2, 0.4, 0.5]
    d["leg"] = [1, 0, 1, 1, 0, 1]
    pose = np.zeros((7, 37))
    pose[2, 17] = 0.104
    pose[3, 17] = 0.106
    pose[4, 11] = 0.198
    pose[5, 17] = 0.4
    pose[6, 11] = 0.5
    values, summary = demo.knee_error(d, pose)
    assert np.isnan(values[0])
    np.testing.assert_allclose(values[1:], [1, 3, -2, 0, 0], atol=1e-8)
    assert summary["received_ticks"] == 5
    assert summary["knee_installed_rmse_mrad"] == pytest.approx(np.sqrt(14 / 5))
    assert summary["knee_window_160ms_mrad"] is None
    d["installedK"][2] = 0.2
    with pytest.raises(ValueError, match="target mismatch"):
        demo.knee_error(d, pose)
    d["receiving"] = 0
    assert demo.knee_error(d, pose)[1]["knee_installed_rmse_mrad"] is None


def test_public_controller_summary_binds_all_matched_outcomes():
    root = Path("review/g1-accord")
    if not (root / "demo.json").exists():
        pytest.skip("Accord presentation not generated")
    record = json.loads((root / "demo.json").read_bytes())
    scoring = json.loads((root / "contact.json").read_bytes())
    for key in ("matrix_sha256", "summary_sha256"):
        assert record[key] == scoring[key]
    index = {(r["seed"], r["case"]): r["arms"] for r in scoring["rows"]}
    for sample in record["candidates"] + record["regressions"]:
        arms = index[sample["seed"], sample["case"]]
        for key in ("passed", "clean_pass", "fall", "stop"):
            assert sample[key] == [arms[name][key] for name in demo.ROLES]
    for row in record["episodes"]:
        arm, seed = row["actor"].split("_")
        score = index[seed, row["case"]][arm]
        for key in (
            "pose_sha256",
            "csv_sha256",
            "diag_sha256",
            "drive_sha256",
            "servo_sha256",
        ):
            assert row[key] == score[key]
        assert row["knee_installed_rmse_mrad"] == pytest.approx(score["knee_rmse"])
        assert row["knee_window_160ms_mrad"] == pytest.approx(score["window_knee"])
        assert row["received_ticks"] == score["rx_ticks"]
        assert row["installed_step_nm"] == pytest.approx(score["after_max"])
