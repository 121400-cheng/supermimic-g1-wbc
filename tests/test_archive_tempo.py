"""Audit pairing, startup decisions and self-contained Tempo archive."""

from __future__ import annotations
import csv
from hashlib import sha256
import subprocess
import sys

import pytest

from tools import archive_tempo as ar


def campaign():
    ev = ar.ev
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        landing_sha256=ev.PRIOR,
        timing_sha256=ev.pv.old.RAW_SHA,
    )
    rows = []
    for a in ev.ACTORS:
        for c in cases:
            outputs = {k: a + "/" + c["case"] + v for k, v in ar.FILES.items()}
            rows.append(dict(c, **outputs, actor=a, ticks=1000))
    data = dict(
        matrix_sha256="matrix", complete=True, actors=list(ev.ACTORS), episodes=rows
    )
    audit = dict(
        native_regenerated=True,
        episodes=630,
        ticks=630000,
        historical_matches=80,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_fixed_pairing_and_audit(monkeypatch):
    audit, matrix, data = campaign()
    monkeypatch.setattr(ar.ev, "matrix", lambda: matrix["protocol"]["cases"])
    choices, index = ar.validate(audit, matrix, data)
    assert [(c["case"], s) for c, s, _ in choices] == [
        ("gap239_offset117_v81_primary", "s1"),
        ("gap269_offset-102_v80_both", "s1"),
        ("gap257_offset-121_v79_stress", "s1"),
    ]
    assert ar.ARMS == (
        "balance",
        "landing",
        "guard",
        "smooth",
        "blend",
        "pace",
        "tempo",
    )
    assert len({(c["case"], a) for c, _, actors in choices for a in actors}) == 21
    assert [c["timed"] for c, _, _ in choices] == [False, True, True]
    assert [c["group"] for c, _, _ in choices] == ["regression", "regression", "stress"]
    for updates in (
        dict(historical_matches=79),
        dict(historical_matches=81),
        dict(native_regenerated=False),
        dict(ticks=0),
        dict(matrix_sha256="other"),
    ):
        with pytest.raises(ValueError):
            ar.validate(dict(audit, **updates), matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, complete=False))
    index["tempo_s1", ar.TRIALS[0][0]]["csv"] = "../wrong"
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, data)


def test_sparse_scene_is_checked(tmp_path):
    base = b"abcdef"
    assert ar.patch_scene(base, [(0, 98), (4, 48)]) == b"bbcd0f"
    assert ar.patch_scene(base, []) == base
    for bad in (
        [(0, 1), (0, 2)],
        [(2, 1), (1, 2)],
        [(-1, 2)],
        [(6, 2)],
        [(2, 256)],
        [(False, 1)],
    ):
        with pytest.raises(ValueError):
            ar.patch_scene(base, bad)
    assert load_runner(tmp_path)["patch_scene"](base, [(3, 98)]) == b"abcbef"


def load_runner(tmp_path):
    ns = dict(__name__="sil", __file__=str(tmp_path / "run_sil.py"))
    exec(compile(ar.RUNNER, "run_sil.py", "exec"), ns)
    return ns


def test_standalone_integrity_before_compilation(tmp_path):
    run = tmp_path / "run_sil.py"
    run.write_text(
        ar.RUNNER.replace("@@MANIFEST@@", sha256(b"{}").hexdigest()), encoding="utf-8"
    )
    (tmp_path / "manifest.json").write_text("changed", encoding="ascii")
    result = subprocess.run(
        [sys.executable, "-B", run], capture_output=True, text=True, timeout=20
    )
    assert result.returncode and "Missing or modified file" in result.stderr
    for hook in (
        '"-DPY="+sys.executable',
        'ROOT/"fallback.onnx"',
        'ROOT/(spec["case"]+".ns")',
        'runner=build/"landing/anchor/runner"',
        '"g1_tempo_sim"',
        '"tools/tempo_rt"',
        "verify_positions(base",
        "all 105",
    ):
        assert hook in ar.RUNNER


def test_dynamic_clipping_is_measured_not_suppressed():
    d = dict(
        profile="dynamic",
        thermal_clipped=11,
        speed_clipped=5,
        dynamic_clipped=12,
        joint_ticks=58,
        invalid_inputs=0,
        peak_output_ratio=0.96,
    )
    assert ar.drive_ok(d, 2, "dynamic")
    assert ar.drive_ok(
        dict(
            d, profile="nominal", thermal_clipped=0, speed_clipped=0, dynamic_clipped=0
        ),
        2,
        "nominal",
    )
    assert not ar.drive_ok(dict(d, profile="nominal"), 2, "nominal")
    for change in (
        dict(thermal_clipped=-2),
        dict(dynamic_clipped=17),
        dict(dynamic_clipped=10),
        dict(peak_output_ratio=1.002),
        dict(invalid_inputs=1),
        dict(profile="nominal"),
    ):
        assert not ar.drive_ok(dict(d, **change), 2, "dynamic")


def packet_fixture(folder, modify=None, hold=False):
    plant = folder / "plant.csv"
    plant.write_text(
        "policy_seq,packet_seq,applied_seq,stop,send_age_us\n1,0,0,0,0\n1,1,1,0,2000\n1,2,1,0,2000\n",
        encoding="ascii",
    )
    first = dict(
        tick=0,
        seq=1,
        actuator_ms=8,
        enabled=1,
        near=1,
        adaptive=0,
        eta=105,
        chosen_eta=105,
        preview=-1,
        preview_epoch=0,
        gate=2,
        prime_age=0,
        prime_eta=0,
        discrepancy=0,
        peak_speed=0,
        prep_mm=0,
        lag_ms=8,
        used_ms=8,
        load_p=0,
        tilt_change=0,
        long_hit=-1,
        policy_age_ms=8,
        retry=1,
        trigger=0,
        compact=0,
        caution=0.33,
        hazard=0.16,
        tilt_rad=0.18,
        drift_mm=-65 if hold else -0.6,
        stage=1,
        elapsed=0,
        ordinal=1,
        held=int(hold),
        constrained=int(not hold),
        progress=0.35,
        dx900=0.58,
        vx600=0.45,
        slow=0.74,
        pair_p=0.93,
        next_risk=0.29,
        fore_mm=-0.7,
        compensated=int(not hold),
        skip=0,
        leg=0,
        candidate=1,
        ff=0,
        bias=0,
        stance=0,
        waist=0,
    )
    second = dict(
        first,
        tick=1,
        adaptive=-1,
        trigger=-1,
        gate=0,
        eta=0,
        chosen_eta=0,
        retry=0,
        caution=0,
        hazard=0,
        tilt_rad=0,
        drift_mm=0,
        progress=0,
        dx900=0,
        vx600=0,
        slow=0,
        pair_p=0,
        next_risk=0,
        fore_mm=0,
        candidate=-1,
        elapsed=2,
        ff=0.2,
        bias=0.001,
    )
    diag = folder / "trace.diag.csv"
    with diag.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(first))
        out.writeheader()
        out.writerows(
            [dict(first, **(modify or {})), second, dict(second, tick=2, elapsed=4)]
        )
    return plant, diag


def test_recovery_is_guarded_and_reaches_receiver(tmp_path):
    p, d = packet_fixture(tmp_path)
    state = ar.signals(p, d, "tempo")
    assert (
        state["rx_retry_ms"]
        == state["rx_penalized_ms"]
        == state["rx_compensated_ms"]
        == state["rx_progress_ms"]
        == state["rx_constrained_ms"]
        == 2
    )
    assert state["retries"] == state["plans"] == state["retry_plans"] == 1
    assert load_runner(tmp_path)["signals"](p, d, "tempo") == state
    for other in ("guard", "smooth", "blend", "pace", "balance", "landing"):
        with pytest.raises(ValueError):
            ar.signals(p, d, other)
    for edits in (
        dict(gate=3),
        dict(policy_age_ms=42),
        dict(near=0),
        dict(hazard=1.1),
        dict(ff=4.1),
        dict(trigger=-1),
        dict(compensated=0),
        dict(drift_mm="nan"),
        dict(caution=1.2),
        dict(dx900=3.0),
        dict(slow=0.1),
        dict(constrained=0),
        dict(ordinal=2),
        dict(pair_p=1.05),
        dict(progress=-0.2),
    ):
        p, d = packet_fixture(tmp_path, edits)
        with pytest.raises(ValueError):
            ar.signals(p, d, "tempo")


def test_guard_only_bypasses_inverse_within_first_action(tmp_path):
    a, b = packet_fixture(tmp_path, hold=True)
    report = ar.signals(a, b, "tempo")
    assert report["held_plans"] == 1 and report["rx_held_ms"] == 2
    assert not report["rx_compensated_ms"] and not report["rx_constrained_ms"]
    for tamper in (
        dict(fore_mm=0.01),
        dict(drift_mm=-59.0),
        dict(compensated=1),
        dict(constrained=1),
        dict(ordinal=2),
    ):
        a, b = packet_fixture(tmp_path, tamper, hold=True)
        with pytest.raises(ValueError):
            ar.signals(a, b, "tempo")


def test_trial_outputs_never_collide(tmp_path):
    env = load_runner(tmp_path)

    def simulate(trial, folder, build, probe):
        assert folder.name == trial["case"]
        return {"tempo_s1": folder.name}

    env["simulate"] = simulate
    result = env["reproduce"](
        {"trials": [dict(case=k) for k, _ in ar.TRIALS]},
        tmp_path / "output",
        tmp_path,
        False,
    )
    assert result == {k: {"tempo_s1": k} for k, _ in ar.TRIALS}
