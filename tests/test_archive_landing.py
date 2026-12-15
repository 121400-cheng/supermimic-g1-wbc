"""Audit pairing, startup decisions and self-contained Landing archive."""

from __future__ import annotations
import csv
from hashlib import sha256
import subprocess
import sys

import pytest

from tools import archive_landing as ar


def campaign():
    ev = ar.ev
    cases = ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        anchor_sha256=ev.PRIOR,
        trace_sha256=ev.TRACE,
        replication_sha256=ev.REPLICATION,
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
        episodes=600,
        ticks=600000,
        historical_matches=40,
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_fixed_pairing_and_audit():
    audit, matrix, data = campaign()
    choices, index = ar.validate(audit, matrix, data)
    assert [(c["case"], s) for c, s, _ in choices] == [
        ("gap226_offset-123_v81_combined_both", "s2"),
        ("gap244_offset104_v80_combined_both", "s1"),
    ]
    assert ar.ARMS == ("short", "lite", "gate", "rescue", "balance", "landing")
    assert len({a for _, _, actors in choices for a in actors}) == 12
    assert all(
        c["dynamic"] and c["timed"] and c["group"] == "regression"
        for c, _, _ in choices
    )
    for updates in (
        dict(historical_matches=39),
        dict(historical_matches=46),
        dict(native_regenerated=False),
        dict(ticks=0),
        dict(matrix_sha256="other"),
    ):
        with pytest.raises(ValueError):
            ar.validate(dict(audit, **updates), matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, complete=False))
    index["short_s2", ar.TRIALS[0][0]]["csv"] = "../wrong"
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
        'spec["folder"]/"fallback.onnx"',
        'ROOT/spec["seed"]/"policy.ns"',
        'runner=build/"anchor/runner"',
        '"g1_landing_sim"',
        '"tools/landing_rt"',
        "verify_positions(base",
        "all 60",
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
    assert ar.drive_ok(d, 2)
    for change in (
        dict(thermal_clipped=-2),
        dict(dynamic_clipped=17),
        dict(dynamic_clipped=10),
        dict(peak_output_ratio=1.002),
        dict(invalid_inputs=1),
        dict(profile="nominal"),
    ):
        assert not ar.drive_ok(dict(d, **change), 2)


def packet_fixture(folder, modify=None):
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
        drift_mm=-0.6,
        stage=1,
        elapsed=0,
        compensated=1,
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
    state = ar.signals(p, d, "landing")
    assert (
        state["rx_retry_ms"]
        == state["rx_penalized_ms"]
        == state["rx_compensated_ms"]
        == 2
    )
    assert state["retries"] == state["plans"] == state["retry_plans"] == 1
    assert load_runner(tmp_path)["signals"](p, d, "landing") == state
    for other in ("lite", "short", "rescue", "balance"):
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
    ):
        p, d = packet_fixture(tmp_path, edits)
        with pytest.raises(ValueError):
            ar.signals(p, d, "landing")


def test_lossless_models_different_seeds(tmp_path):
    base = bytes([0, 123, 44, 0, 0])
    other = bytes([22, 1, 3, 0, 0])
    delta = ar.toggle(base, other)
    assert len(delta) == 5
    assert load_runner(tmp_path)["toggle"](base, delta) == other
    with pytest.raises(ValueError, match="length"):
        ar.toggle(base, delta[:-1])
