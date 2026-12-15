"""Exercise the audited Foresight archive contract without requiring original run directories."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from tools import archive_foresight as ar
from tools import eval_foresight as ev


def campaign():
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        cadence_sha256=ev.HISTORY,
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
        episodes=492,
        ticks=492000,
        historical_matches=20,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_verified_primary_and_tamper_controls():
    audit, matrix, data = campaign()
    cases, index = ar.validate(audit, matrix, data)
    assert len(cases) == 5 and len(index) == 492
    assert [r["width_mm"] for r in cases] == [206, 221, 236, 258, 272]
    assert all(
        c["budget_ms"] == 8
        and c["group"] == "primary"
        and not c["dynamic"]
        and not c["timed"]
        for c in cases
    )
    assert ar.ARMS == ("relay", "predict", "compensate", "combined", "foresight")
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
    index["foresight_s1", cases[0]["case"]]["drive_file"] = "../wrong.drive.json"
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, data)


def test_runner_packet_timing_and_activation_contract(tmp_path):
    trace = tmp_path / "trace.csv"
    d = tmp_path / "d.csv"
    trace.write_text(
        "policy_seq,packet_seq,applied_seq,stop,send_age_us\n1,0,0,0,0\n1,1,1,0,2000\n1,2,1,0,2000\n",
        encoding="ascii",
    )
    rows = [
        "tick,seq,actuator_ms,pulse,lift,lead,residual,bias,near,enabled",
        "0,1,8,0,0,0,0.001,0.001,1,1",
        "1,1,8,-1,0.006,0.001,0,0.007,1,1",
        "2,1,8,-1,0,0.001,0,0.001,1,1",
    ]

    def write(lines):
        d.write_text("\n".join(lines) + "\n", encoding="ascii")

    write(rows)
    v = ar.signals(trace, d)
    assert v == dict(
        lift_ms=2, lead_ms=4, residual_ms=2, bias_ms=6, rx_bias_ms=4, pulses=1
    )
    assert [a for a in ar.ARMS if ar.active(a, v)] == ["foresight"]
    assert not ar.active("foresight", dict(v, rx_bias_ms=0))
    assert not ar.active("foresight", dict(v, pulses=0))
    namespace = dict(__name__="offline_runner", __file__=str(tmp_path / "run_sil.py"))
    exec(compile(ar.RUNNER, "run_sil.py", "exec"), namespace)
    assert namespace["signals"](trace, d) == v
    assert namespace["active"]("foresight", v)
    for key, change in (
        ("1,1,8", "1,1,12"),
        ("0.006", "0.008"),
        ("0.007", "nan"),
        ("0.007,1,1", "0.007,0,1"),
    ):
        write([rows[0], rows[1], rows[2].replace(key, change), rows[3]])
        with pytest.raises(ValueError):
            ar.signals(trace, d)
    write(rows)
    trace.write_text(trace.read_text().replace("1,2,1,0,2000", "1,2,1,0,0"))
    with pytest.raises(ValueError, match="packet"):
        ar.signals(trace, d)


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
