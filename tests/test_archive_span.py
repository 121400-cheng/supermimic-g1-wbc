"""Exercise the audited Span archive contract without requiring original run directories."""

from hashlib import sha256
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

from tools import archive_span as ar
from tools import eval_span as ev


def campaign():
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        arc_sha256=ev.PRIOR,
    )
    rows = []
    for a in ev.ACTORS:
        for c in cases:
            outputs = {k: f"{a}/{c['case']}{v}" for k, v in ev.FILES.items()}
            rows.append(dict(c, **outputs, actor=a, ticks=1000))
    data = dict(
        matrix_sha256="matrix", complete=True, actors=list(ev.ACTORS), episodes=rows
    )
    audit = dict(
        native_regenerated=True,
        episodes=480,
        ticks=480000,
        historical_matches=16,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_verified_primary_and_tamper_controls():
    audit, matrix, data = campaign()
    cases, index = ar.validate(audit, matrix, data)
    assert len(cases) == 5 and len(index) == 480
    assert [r["width_mm"] for r in cases] == [211, 229, 245, 257, 271]
    assert all(
        c["budget_ms"] == 8
        and c["group"] == "primary"
        and not c["dynamic"]
        and not c["timed"]
        for c in cases
    )
    assert ar.ARMS == ("relay", "arc", "free", "lock", "passive", "span")
    assert len(ev.FILES) == 5 and set(ev.HASHES) == set(ev.FILES)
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
    index["arc_s1", cases[0]["case"]]["drive_file"] = "../wrong.drive.json"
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
        "tick,seq,actuator_ms,pulse,lift,lead,residual,bias,near,enabled,stage,leg,window,fixed,fixed_eta,adaptive,eta,trigger,ff,request,rate,accel,elapsed,skip,locked,epoch\n"
        "0,1,8,-1,0,0,0,0,1,1,1,0,78,-1,0,0,70,0,0,0,0,0,0,0,0,1\n"
        "1,1,8,-1,0,0,0,.003,1,1,1,0,80,-1,0,-1,0,-1,.25,.004,.03,.2,2,0,0,1\n"
        "2,2,8,-1,0,0,0,.009,1,1,1,0,80,-1,0,-1,0,-1,.5,.009,.09,.7,4,0,0,1\n",
        encoding="ascii",
    )
    return plant, diag


def test_causal_packet_accounting(tmp_path):
    plant, d = signal_files(tmp_path)
    values = ar.signals(plant, d, "arc")
    assert values["triggers"] == values["plans"] == 1
    assert values["peak_ff_nm"] == 0.5
    assert values["bias_ms"] == values["ff_ms"] == 4
    assert values["rx_bias_ms"] == values["rx_ff_ms"] == 2
    namespace = dict(__name__="offline_runner", __file__=str(tmp_path / "run_sil.py"))
    exec(compile(ar.RUNNER, "run_sil.py", "exec"), namespace)
    assert namespace["signals"](plant, d, "arc") == values
    for a in ("lock", "free", "span"):
        assert ar.signals(plant, d, a) == values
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
            ar.signals(plant, d, "arc")
    d.write_text(raw)
    plant.write_text(plant.read_text().replace("2,2,1,0,2000", "2,2,1,0,0"))
    with pytest.raises(ValueError, match="packet"):
        ar.signals(plant, d, "arc")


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
    assert ar.verify_vectors(tmp_path, p, d, "arc") == dict(
        ticks=3, joint_samples=87, rx_ff_ms=2
    )
    # Same peak but wrong torque sign or axis must fail.
    for wrong in (vector(0.25), vector(-0.25, 0)):
        received.write_bytes(empty + empty + wrong)
        with pytest.raises(ValueError, match="received"):
            ar.verify_vectors(tmp_path, p, d, "arc")
    received.write_bytes(empty + empty + vector(-0.25))
    for wrong in (
        vector(0.5),
        vector(-0.25, 1),
        vector(-0.25, 9),
        vector(float("nan")),
    ):
        sent.write_bytes(empty + wrong + vector(0.5))
        with pytest.raises(ValueError):
            ar.verify_vectors(tmp_path, p, d, "arc")


def test_instrument_only_working_copy(tmp_path):
    src = tmp_path / "cpp_deploy/src"
    src.mkdir(parents=True)
    for unit in ("main_cpp_sim.cpp", "mujoco_backend.cpp"):
        shutil.copyfile(Path("cpp_deploy/src") / unit, src / unit)
    ar.instrument(tmp_path)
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
        return dict(rx_bias_ms=4, triggers=2, rx_ff_ms=4 if a == "arc" or full else 0)

    monkeypatch.setattr(ar, "signals", signals)
    monkeypatch.setattr(
        ar,
        "first_suppression",
        lambda free, lock: free["csv"].name.startswith(cases[1]["case"]),
    )
    chosen, _, _, seed, counts = ar.decide(tmp_path, cases, index)
    assert chosen == cases[1] and seed == ev.SEEDS[0] and all(counts.values())
    chosen, _, _, seed, counts = ar.decide(tmp_path, [cases[0], cases[2]], index)
    assert chosen == cases[0] and seed == ev.SEEDS[0] and sum(counts.values()) == 6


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


def test_first_block_needs_pose_equality_and_actual_receipt(tmp_path):
    plant, d = signal_files(tmp_path)
    pose = tmp_path / "free.pose"
    pose.write_bytes(bytes(4 * 37 * 8))
    other = tmp_path / "lock.diag"
    other.write_text(
        d.read_text().replace("0,70,0,0,0,0,0,0,0,0,1", "0,70,0,0,0,0,0,0,5,1,1")
    )
    z = tmp_path / "lock.pose"
    z.write_bytes(pose.read_bytes())
    free = dict(csv=plant, diag=d, pose=pose)
    lock = dict(diag=other, pose=z)
    assert ar.first_suppression(free, lock)
    plant.write_text(plant.read_text().replace("2,2,1", "2,2,0"))
    assert not ar.first_suppression(free, lock)
    z.write_bytes(b"x" + z.read_bytes()[1:])
    with pytest.raises(ValueError, match="history"):
        ar.first_suppression(free, lock)


def test_only_full_foot_has_higher_planning_budget(tmp_path):
    p, d = signal_files(tmp_path)
    d.write_text(d.read_text().replace(".009", ".053"))
    with pytest.raises(ValueError, match="correction"):
        ar.signals(p, d, "arc")
    assert ar.signals(p, d, "span")["plans"] == 1
    d.write_text(d.read_text().replace(".053", ".056"))
    with pytest.raises(ValueError, match="correction"):
        ar.signals(p, d, "span")
    assert "g1_span_sim" in ar.RUNNER and "g1_arc_sim" not in ar.RUNNER
    assert "tools/span_rt" in ar.RUNNER
