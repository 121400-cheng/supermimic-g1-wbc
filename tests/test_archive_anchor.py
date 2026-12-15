"""Exercise the audited Anchor archive contract without requiring original run directories."""

import csv
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

from tools import archive_anchor as ar
from tools import eval_anchor as ev


def campaign():
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        reach_sha256=ev.PRIOR,
    )
    rows = []
    for a in ev.ACTORS:
        for c in cases:
            outputs = {k: f"{a}/{c['case']}{v}" for k, v in ar.FILES.items()}
            rows.append(dict(c, **outputs, actor=a, ticks=1000))
    data = dict(
        matrix_sha256="matrix", complete=True, actors=list(ev.ACTORS), episodes=rows
    )
    audit = dict(
        native_regenerated=True,
        episodes=720,
        ticks=720000,
        historical_matches=24,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_verified_primary_and_tamper_controls():
    audit, matrix, data = campaign()
    cases, index = ar.validate(audit, matrix, data)
    assert len(cases) == 15 and len(index) == 720
    assert [r["width_mm"] for r in cases] == [219, 237, 252, 265, 273] * 3
    assert all(
        c["budget_ms"] == 8
        and c["group"] in ar.GROUPS
        and c["dynamic"] == c["timed"] == (c["group"] == "both")
        for c in cases
    )
    assert ar.ARMS == ev.ARMS
    assert len(ar.FILES) == 5 and set(ev.HASHES) == set(ar.FILES)
    for change in (
        dict(native_regenerated=False),
        dict(ticks=0),
        dict(historical_matches=19),
        dict(matrix_sha256="other"),
    ):
        with pytest.raises(ValueError):
            ar.validate(dict(audit, **change), matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, complete=False))
    shuffled = [*data["episodes"][:-1], data["episodes"][0]]
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, episodes=shuffled))
    index["tide_s1", cases[0]["case"]]["drive_file"] = "../wrong.drive.json"
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, data)


def signal_files(tmp):
    plant = tmp / "trace.csv"
    plant.write_text(
        "policy_seq,packet_seq,applied_seq,stop,send_age_us\n1,0,0,0,0\n1,1,1,0,2000\n2,2,1,0,2000\n",
        encoding="ascii",
    )
    diag = tmp / "trace.diag.csv"
    diag.write_text(
        "tick,seq,actuator_ms,pulse,lift,lead,residual,bias,near,enabled,stage,leg,window,fixed,fixed_eta,adaptive,eta,trigger,ff,request,rate,accel,elapsed,skip,locked,epoch,dz_mm,old_dz_mm,bound_mm,second,segments\n"
        "0,1,8,-1,0,0,0,0,1,1,1,0,78,-1,0,0,70,0,0,0,0,0,0,0,0,1,-7.5,-2.5,0,0,0\n"
        "1,1,8,-1,0,0,0,.003,1,1,1,0,80,-1,0,-1,0,-1,.25,.004,.03,.2,2,0,0,1,0,0,0,0,0\n"
        "2,2,8,-1,0,0,0,.009,1,1,1,0,80,-1,0,-1,0,-1,.5,.009,.09,.7,4,0,0,1,0,0,0,0,0\n",
        encoding="ascii",
    )
    rows = read_rows(diag)
    for i, row in enumerate(rows):
        row.update(
            long_hit="-1",
            long_eta="0",
            early_l="0",
            early_r="0",
            chosen_eta="70" if i == 0 else "0",
            model_mm="0",
            seed_mm="0",
            fore_mm="0",
            place_mm="0",
            candidate="-1",
            stance="0",
            waist="0",
            support_z="0",
            path_delta="0",
            preview="-1",
            preview_epoch="0",
            gate="0",
            prime_age="0",
            use_warm="0",
            veto="0",
            discrepancy="0",
            lag_ms="8",
            used_ms="8",
            load_p="0",
            tilt_change="0",
            peak_speed="0",
            prep_mm="0",
            prime_eta="0",
            policy_age_ms="0",
        )
    write_rows(diag, rows)
    return plant, diag


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_causal_packet_accounting(tmp_path):
    plant, d = signal_files(tmp_path)
    values = ar.signals(plant, d, "tide")
    assert values["triggers"] == values["plans"] == 1
    assert values["peak_ff_nm"] == 0.5
    assert values["bias_ms"] == values["ff_ms"] == 4
    assert values["rx_bias_ms"] == values["rx_ff_ms"] == 2
    namespace = dict(__name__="offline_runner", __file__=str(tmp_path / "run_sil.py"))
    exec(compile(ar.RUNNER, "run_sil.py", "exec"), namespace)
    assert namespace["signals"](plant, d, "tide") == values

    for a in ("fixed", "passive", "relay"):
        with pytest.raises(ValueError):
            ar.signals(plant, d, a)
    raw = d.read_text()
    for key, change in (
        (",70,", ",30,"),
        (".25", "nan"),
        (".25", "4.3"),
        (".003", ".005"),
        (".003,1,1", ".003,0,1"),
    ):
        d.write_text(raw.replace(key, change))
        with pytest.raises(ValueError):
            ar.signals(plant, d, "tide")
    d.write_text(raw)
    plant.write_text(plant.read_text().replace("2,2,1,0,2000", "2,2,1,0,0"))
    with pytest.raises(ValueError, match="packet"):
        ar.signals(plant, d, "tide")


def test_backend_records_signed_joint_values(tmp_path):
    p, d = signal_files(tmp_path)

    def vector(value, j=3):
        x = [0.0] * 29
        x[j] = value
        return struct.pack("<29f", *x)

    empty = vector(0)
    sent = tmp_path / "sent.f32"
    received = tmp_path / "received.f32"
    sent.write_bytes(empty + vector(-0.25) + vector(0.5))
    received.write_bytes(empty + empty + vector(-0.25))
    assert ar.verify_vectors(tmp_path, p, d, "tide") == dict(
        ticks=3, joint_samples=87, rx_ff_ms=2
    )
    # Same peak but wrong torque sign or axis must fail.
    for wrong in (vector(0.25), vector(-0.25, 0)):
        received.write_bytes(empty + empty + wrong)
        with pytest.raises(ValueError, match="received"):
            ar.verify_vectors(tmp_path, p, d, "tide")
    received.write_bytes(empty + empty + vector(-0.25))
    for wrong in (
        vector(0.5),
        vector(-0.25, 1),
        vector(-0.25, 9),
        vector(float("nan")),
    ):
        sent.write_bytes(empty + wrong + vector(0.5))
        with pytest.raises(ValueError):
            ar.verify_vectors(tmp_path, p, d, "tide")


def test_instrument_only_working_copy(tmp_path):
    src = tmp_path / "cpp_deploy/src"
    src.mkdir(parents=True)
    for unit in ("main_cpp_sim.cpp", "mujoco_backend.cpp"):
        shutil.copyfile(Path("cpp_deploy/src") / unit, src / unit)
    ar.instrument(tmp_path)
    pivot = Path("tools/pivot_rt/pivot.hpp")
    (tmp_path / pivot).parent.mkdir(parents=True)
    shutil.copyfile(pivot, tmp_path / pivot)
    ar.instrument_positions(tmp_path)
    assert "reach_reference" in (tmp_path / pivot).read_text(encoding="utf8")
    assert (src / "main_cpp_sim.cpp").read_text(encoding="utf8").count(
        'ff_audit("sent.f32"'
    ) == 1
    assert (src / "mujoco_backend.cpp").read_text(encoding="utf8").count(
        'ff_audit("received.f32"'
    ) == 1
    (src / "main_cpp_sim.cpp").write_text("missing")
    with pytest.raises(ValueError, match="point"):
        ar.instrument(tmp_path)


def test_pick_first_receiver_coverage_and_fallback(tmp_path, monkeypatch):
    audit, matrix, data = campaign()
    cases, index = ar.validate(audit, matrix, data)
    for row in index.values():
        row.update(
            csv_sha256="synthetic", diag_sha256="synthetic", pose_sha256="synthetic"
        )
    monkeypatch.setattr(ar, "check", lambda *args: None)

    def signals(p, d, a):
        full = p.name.startswith(cases[1]["case"])
        return dict(
            rx_bias_ms=4,
            triggers=2,
            rx_ff_ms=4 if a == "tide" or full else 0,
            rx_tilt_ms=2 * int(full),
            rx_lag_ms=2 * int(full),
            rx_warm_ms=2 * int(full),
            rx_confirmed_ms=2 * int(full),
            rx_waist_ms=2 * int(full),
            rx_stance_ms=2 * int(full),
        )

    monkeypatch.setattr(ar, "signals", signals)
    chosen, _, _, seed, counts = ar.decide(tmp_path, cases, index)
    assert chosen == cases[1] and seed == ev.SEEDS[0] and all(counts.values())
    chosen, _, _, seed, counts = ar.decide(tmp_path, [cases[0], cases[2]], index)
    assert chosen == cases[0] and seed == ev.SEEDS[0] and sum(counts.values()) == 9
    assert len(counts) == 27
    chosen, *_ = ar.decide(tmp_path, [cases[11], cases[6], cases[3]], index)
    assert chosen == cases[3]  # jitter first on equal coverage
    chosen, *_ = ar.decide(tmp_path, [cases[11], cases[6]], index)
    assert chosen == cases[6]


def test_runner_rejects_manifest_before_build(tmp_path):
    script = tmp_path / "run_sil.py"
    file = tmp_path / "manifest.json"
    script.write_text(
        ar.RUNNER.replace("@@MANIFEST@@", sha256(b"{}").hexdigest()), encoding="utf-8"
    )
    file.write_text("changed", encoding="ascii")
    p = subprocess.run(
        [sys.executable, "-B", script],
        check=False,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert p.returncode != 0 and "Missing or modified file" in p.stderr


def test_independent_scoring_and_csv_integrity(tmp_path):
    script = tmp_path / "run_sil.py"
    namespace = dict(__name__="archive_probe", __file__=str(script))
    exec(compile(ar.RUNNER, str(script), "exec"), namespace)
    spec = dict(duration_s=7, speed_cm_s=81, gaps_m=[[1.136, 1.378], [2.778, 3.06]])
    header = "t,x,y,vx_heading,trailing_ankle_x,survived,stop,left_wall,right_wall"
    rows = [
        f"{i / 500},{i * 0.81 / 500},0,.81,{i * 0.81 / 500 - 0.1},1,0,0,0"
        for i in range(1, 3501)
    ]
    path = Path(tmp_path) / "trace.csv"

    def score():
        path.write_text("\n".join([header, *rows]) + "\n", encoding="ascii")
        return namespace["score"](path, spec)

    assert score()["passed"]
    rows[2000] = "4.002,3.24,.26,.81,3.1,1,0,1,0"
    outcome = score()
    assert not outcome["passed"] and outcome["wall_ms"] == 2
    rows[2000] = "4.002,3.24,nan,.81,3.1,1,0,1,0"
    with pytest.raises(ValueError, match="sample"):
        score()


def test_vertical_margins_and_bounds_are_distinct(tmp_path):
    p, d = signal_files(tmp_path)
    text = d.read_text()
    d.write_text(text.replace("-7.5,-2.5,0,0,0", "-89.,-44.,-2.2,.018,8"))
    assert ar.signals(p, d, "tide")["plans"] == 1

    for value in (
        "-90.1,0,0,0,0",
        "0,45.5,0,0,0",
        "0,0,0,.019,7",
        "0,0,0,0,9",
        "0,0,nan,0,1",
    ):
        d.write_text(text.replace("-7.5,-2.5,0,0,0", value))
        with pytest.raises(ValueError, match="vertical"):
            ar.signals(p, d, "tide")
    assert "tools/anchor_rt" in ar.RUNNER and "g1_anchor_sim" in ar.RUNNER
    assert "nine arms and all 45" in ar.RUNNER


def test_selected_eta_and_priority(tmp_path):
    p, d = signal_files(tmp_path)
    rows = read_rows(d)
    rows[0].update(
        adaptive=-1,
        trigger=-1,
        eta=0,
        chosen_eta=0,
        stage=0,
        leg=-1,
        dz_mm=0,
        old_dz_mm=0,
        early_l=0.95,
    )
    rows[1].update(
        trigger=0,
        long_hit=0,
        long_eta=135,
        early_l=0.96,
        chosen_eta=135,
        candidate=2,
        elapsed=0,
        seed_mm=2.0,
        model_mm=4.0,
        fore_mm=-1.0,
        place_mm=6.0,
        path_delta=0.01,
    )
    rows[2].update(elapsed=2, stance=0.015, waist=0.01, bias=0.015)
    write_rows(d, rows)
    assert ar.signals(p, d, "reach")["advanced_plans"] == 1
    for a in ("short", "confirm", "tide", "anchor"):
        with pytest.raises(ValueError):
            ar.signals(p, d, a)
    rows[1].update(adaptive=0, eta=89)
    write_rows(d, rows)
    with pytest.raises(ValueError, match="chosen ETA"):
        ar.signals(p, d, "reach")
    rows[1]["chosen_eta"] = 89
    write_rows(d, rows)
    assert ar.signals(p, d, "reach")["advanced_plans"] == 0
    rows[0]["early_l"] = 0.2
    write_rows(d, rows)
    with pytest.raises(ValueError, match="confirmation"):
        ar.signals(p, d, "reach")


def test_target_receiver_rejects_wrong_axis_and_sign(tmp_path):
    p, d = signal_files(tmp_path)

    def vector(values):
        u = [0.0] * 29
        for k, v in values.items():
            u[k] = v
        return struct.pack("<29f", *u)

    z = vector({})
    a = vector({0: 0.003, 9: -0.002, 14: 0.001})
    b = vector({3: -0.009})
    ref = tmp_path / "baseline.f32"
    sent = tmp_path / "target_sent.f32"
    received = tmp_path / "target_received.f32"
    ref.write_bytes(z * 3)
    sent.write_bytes(z + a + b)
    received.write_bytes(z + z + a)
    rows = read_rows(d)
    rows[1].update(stance=0.002, waist=0.001)
    write_rows(d, rows)
    proof = ar.verify_positions(tmp_path, p, d, "reach")
    assert proof["target_links"] == 2 and proof["target_joint_samples"] == 58
    assert proof["actual_rx_ms"] == dict(swing=2, stance=2, waist=2)
    with pytest.raises(ValueError, match="axes"):
        ar.verify_positions(tmp_path, p, d, "tide")
    received.write_bytes(z + z + vector({0: 0.003, 9: 0.002, 14: 0.001}))
    with pytest.raises(ValueError, match="received target"):
        ar.verify_positions(tmp_path, p, d, "reach")
    received.write_bytes(z + z + a)
    sent.write_bytes(z + a + vector({2: -0.009}))
    with pytest.raises(ValueError, match="axes"):
        ar.verify_positions(tmp_path, p, d, "reach")
    assert "instrument_positions(source)" in ar.RUNNER
    assert "vectors.update(verify_positions(" in ar.RUNNER


def test_matching_confirmation_tilt_and_frozen_delay(tmp_path):
    _, d = signal_files(tmp_path)
    rows = read_rows(d)
    seed = dict(
        rows[0],
        adaptive=-1,
        long_hit=1,
        preview=0,
        preview_epoch=1,
        prep_mm=7,
        long_eta=108,
    )
    confirmation = dict(
        rows[0],
        adaptive=1,
        eta=92,
        prime_age=16,
        gate=1,
        prime_eta=108,
        lag_ms=11,
        used_ms=11,
        load_p=0.6,
        tilt_change=0.08,
        candidate=112,
        use_warm=1,
        veto=1,
    )
    commands = [seed] + [rows[1]] * 7 + [confirmation]

    def confirm(**updates):
        memory = {}
        assert ar.planner(commands, 0, "anchor", memory, -1) == -1
        return ar.planner(
            commands[:-1] + [dict(confirmation, **updates)], 8, "anchor", memory, 1
        )

    assert confirm() == 1
    for kwargs in (
        dict(adaptive=0),
        dict(prime_age=14),
        dict(lag_ms=15),
        dict(discrepancy=3),
        dict(peak_speed=11.05),
        dict(policy_age_ms=49),
    ):
        with pytest.raises(ValueError):
            confirm(**kwargs)
    for gate, edits in (
        (3, dict(adaptive=0)),
        (5, dict(eta=117, discrepancy=25)),
        (7, dict(policy_age_ms=49)),
        (8, dict(peak_speed=11)),
    ):
        assert confirm(gate=gate, **edits, load_p=0, tilt_change=0) == -1
    with pytest.raises(ValueError, match="Uncommitted"):
        confirm(gate=3, adaptive=0)
    # An otherwise matching alarm must not authorize a second trigger.
    memory = {}
    ar.planner(commands, 0, "anchor", memory, -1)
    assert ar.planner(commands, 8, "anchor", memory, 1) == 1
    with pytest.raises(ValueError, match="empty confirmation"):
        ar.planner(commands, 8, "anchor", memory, 1)
    m = {}
    flags = ar.provenance(confirmation, True, m, True, True)
    assert all(flags[k] for k in ("warm", "confirmed", "veto", "lag", "tilt"))
    with pytest.raises(ValueError, match="Changed lag"):
        ar.provenance(dict(rows[1], lag_ms=12, used_ms=12), True, m, False, True)
    assert (
        ar.provenance(dict(rows[1], lag_ms=12, used_ms=11), True, m, False, True)
        == flags
    )


def test_runner_supports_all_three_profiles():
    assert ar.GROUPS == ("jitter", "primary", "both")
    assert '"--drive-profile", spec["drive"]' in ar.RUNNER
    assert (
        '"--durations", ROOT/"policy.ns", "--fallback", ROOT/"fallback.onnx"'
        in ar.RUNNER
    )
