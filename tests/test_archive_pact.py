"""Audit pairing, startup decisions and self-contained Pact archive."""

from __future__ import annotations
import csv
from hashlib import sha256
import math
import struct
import subprocess
import sys

import pytest

from tools import archive_pact as ar


def campaign():
    ev = ar.ev
    # The public summary includes the complete protocol. With the original
    # campaign on disk, also check it against the independently rebuilt matrix.
    cases = ev.read(ev.REVIEW / "summary.json")["protocol"]["cases"]
    if (ev.prior_stage.ROOT / "summary.json").is_file():
        assert cases == ev.matrix()
    plan = dict(
        cases=cases,
        arms=list(ev.ARMS),
        seeds=list(ev.SEEDS),
        screen=ev.SCREEN,
        strata_sha256=ev.PRIOR,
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
        episodes=800,
        ticks=800000,
        historical_matches=90,
        summary_sha256="summary",
        matrix_sha256="matrix",
    )
    return audit, dict(protocol=plan), data


def test_fixed_pairing_and_audit(monkeypatch):
    audit, matrix, data = campaign()
    monkeypatch.setattr(ar.ev, "matrix", lambda: matrix["protocol"]["cases"])
    choices, index = ar.validate(audit, matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, data, dict(audit, summary_sha256="changed"))
    assert ar.validate(None, matrix, data, audit)[0] == choices
    assert [(c["case"], s) for c, s, _ in choices] == [
        ("gap216_offset-97_v81_stress", "s1"),
        ("gap229_offset112_v80_primary", "s1"),
        ("gap256_offset-112_v82_stress", "s1"),
    ]
    assert ar.ARMS == (
        "strata",
        "contact",
        "cautious",
        "send",
        "listen",
        "duplex",
        "fusion",
        "pact",
    )
    assert len({(c["case"], a) for c, _, actors in choices for a in actors}) == 24
    assert [c["timed"] for c, _, _ in choices] == [True, False, True]
    assert [c["group"] for c, _, _ in choices] == ["regression", "regression", "stress"]
    for updates in (
        dict(historical_matches=89),
        dict(historical_matches=91),
        dict(native_regenerated=False),
        dict(ticks=0),
        dict(matrix_sha256="other"),
    ):
        with pytest.raises(ValueError):
            ar.validate(dict(audit, **updates), matrix, data)
    with pytest.raises(ValueError):
        ar.validate(audit, matrix, dict(data, complete=False))
    index["strata_s1", ar.TRIALS[0][0]]["csv"] = "../wrong"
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
        'runner=build/"strata/tempo/landing/anchor/runner"',
        '"g1_pact_sim"',
        '"tools/pact_rt"',
        "verify_positions(base",
        "all 120",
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


def packet_fixture(folder, modify=None, last=None):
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
        drift_mm=-65,
        stage=1,
        elapsed=0,
        ordinal=1,
        held=0,
        constrained=0,
        progress=0,
        dx900=0.58,
        vx600=0.45,
        slow=0.74,
        pair_p=0.93,
        next_risk=0.29,
        fore_mm=-0.7,
        compensated=1,
        skip=0,
        leg=0,
        candidate=1,
        ff=0,
        bias=0,
        stance=0,
        waist=0,
        search=2,
        variant=8,
        tested=4,
        feasible=2,
        chosenZ=3,
        initialZ=2,
        extension=0.02,
        rot_r=0.011,
        rot_p=-0.01,
        mix=0.63,
        uncertain=0.12,
        use_rx=1,
        wrenchOn=1,
        projected=2,
        wrenchVeto=0,
        heightVeto=0,
        riskOn=1,
        penalized=1,
        riskCharge=0.02,
        raw_h=0,
        raw_k=0,
        raw_a=0,
        txActive=1,
        txVeto=0,
        newRx=1,
        send_h=0,
        send_k=0,
        send_a=0,
        packet=0,
        receiving=0,
        fresh=0,
        arrival_ms=-1,
        reclip=0,
        in_h=0,
        in_k=0,
        in_a=0,
        out_h=0,
        out_k=0,
        out_a=0,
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
        variant=0,
        tested=0,
        feasible=0,
        send_h=0.2,
        raw_h=0.3,
        projected=0,
        riskOn=0,
        penalized=0,
        riskCharge=0.0,
        packet=1,
        fresh=1,
        receiving=1,
        arrival_ms=2,
        ff=0.2,
        bias=0.001,
    )
    diag = folder / "trace.diag.csv"
    with diag.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(first))
        out.writeheader()
        out.writerows(
            [
                dict(first, **(modify or {})),
                second,
                dict(
                    dict(second, tick=2, elapsed=4, packet=2, in_h=0.2, out_h=0.15),
                    **(last or {}),
                ),
            ]
        )
    return plant, diag


def test_receiver_timing_and_plan_latch(tmp_path):
    p, d = packet_fixture(tmp_path)
    state = ar.signals(p, d, "pact")
    assert (
        state["retries"]
        == state["mixed_plans"]
        == state["plans"]
        == state["changed_plans"]
        == 1
    )
    assert (
        state["rx_bias_ms"]
        == state["wire_ff_ms"]
        == state["rx_ff_ms"]
        == state["corrected_ms"]
        == 2
    )
    assert state["tx_shaped_ms"] == state["raw_ms"] == 4
    assert state["charged_plans"] == 1
    assert state["peak_delta_nm"] == pytest.approx(0.05)
    assert load_runner(tmp_path)["signals"](p, d, "pact") == state
    for other in ar.ARMS[:-1]:
        with pytest.raises(ValueError):
            ar.signals(p, d, other)
    for first in (
        dict(near=0),
        dict(policy_age_ms=42),
        dict(gate=3),
        dict(progress=0.3),
        dict(hazard=1.01),
        dict(trigger=-1),
        dict(heightVeto=3),
        dict(riskOn=0),
        dict(txActive=0),
        dict(newRx=0),
        dict(penalized=0),
        dict(compensated=0),
        dict(drift_mm="nan"),
        dict(chosenZ=1.9),
        dict(variant=12),
        dict(variant=2, feasible=0),
        dict(ordinal=2),
        dict(uncertain=1.1),
        dict(mix=0.62),
        dict(constrained=1),
    ):
        p, d = packet_fixture(tmp_path, first)
        with pytest.raises(ValueError):
            ar.signals(p, d, "pact")
    for last in (
        dict(use_rx=0),
        dict(receiving=0),
        dict(in_h=0.3),
        dict(out_h=-0.1),
        dict(out_h=0.201),
        dict(reclip=4),
        dict(fresh=0),
        dict(arrival_ms=4),
        dict(packet=1),
        dict(uncertain=0.61),
        dict(mix=0.67),
        dict(raw_h=0.18),
        dict(raw_h=-0.3),
        dict(txVeto=4),
        dict(txActive=0),
        dict(riskOn=1),
    ):
        p, d = packet_fixture(tmp_path, last=last)
        with pytest.raises(ValueError):
            ar.signals(p, d, "pact")


def test_authority_recomputed_from_table_and_query(tmp_path):
    header = tmp_path / "adapt.hpp"
    header.write_text(
        "constexpr double unit[]={1,1,1,1,1,1,1,1};\n"
        "constexpr double h=0.5, prior=0.2;\n"
        "constexpr static double samples[][15]={\n"
        "    {0,0,0,0,0,0,0,0,1,1,0,1,0,0,0},\n"
        "};\n",
        encoding="ascii",
    )
    row = dict.fromkeys(
        "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p".split(), 0.0
    )
    expected = (
        1.0
        / (
            1.0 + math.exp(-(4.5 - 5.5 * 0.1 / 1.2 + 7 * 0.75 / 1.2 - 1.5 * 0.95 / 1.2))
        ),
        0.95 / 1.2,
    )
    assert ar.replay_authority(row, header) == pytest.approx(expected)
    assert load_runner(tmp_path)["replay_authority"](row, header) == pytest.approx(
        expected
    )
    p, d = packet_fixture(tmp_path, dict(riskCharge=0, riskOn=0, penalized=0))
    with pytest.raises(ValueError, match="Unmatched adaptive estimate"):
        ar.signals(p, d, "fusion", header)


def test_signed_probes_cover_all_29_axes(tmp_path):
    p, d = packet_fixture(tmp_path)

    def write(name, peak, axis=0):
        v = [0.0] * 87
        if name in ("sent", "authorized"):
            v[29] = peak
        v[58 + axis] = peak
        (tmp_path / (name + ".f32")).write_bytes(struct.pack("<87f", *v))

    def check(arm="pact"):
        return ar.verify_vectors(tmp_path, p, d, arm)

    write("authorized", 0.3)
    write("sent", 0.2)
    write("wire", 0.2)
    write("received", 0.15)
    assert check() == dict(
        ticks=3,
        joint_samples=87,
        raw_ms=4,
        tx_shaped_ms=4,
        wire_ff_ms=2,
        rx_ff_ms=2,
        corrected_ms=2,
    )
    assert load_runner(tmp_path)["verify_vectors"](tmp_path, p, d, "pact") == check()
    with pytest.raises(ValueError):
        check("landing")
    for name, original in (
        ("authorized", 0.3),
        ("wire", 0.2),
        ("sent", 0.2),
        ("received", 0.15),
    ):
        for delta, axis in (
            (original, 28),
            (-original, 0),
            (0.21, 0),
            (original, 6),
            (0.13, 0),
        ):
            write(name, delta, axis)
            with pytest.raises(ValueError):
                check()
        write(name, original)
    (tmp_path / "wire.f32").write_bytes(b"")
    with pytest.raises(ValueError):
        check()


def test_probe_hook_is_unambiguous(tmp_path):
    path = tmp_path / "cpp_deploy/src/main_cpp_sim.cpp"
    path.parent.mkdir(parents=True)
    text = "#include <fstream>\n    const auto& applied = rx.cmd;\n"
    path.write_text(text * 2)
    with pytest.raises(ValueError):
        ar.instrument_wire(tmp_path)
    path.write_text(text)
    ar.instrument_wire(tmp_path)
    assert path.read_text().index("wire.f32") < path.read_text().index(
        "applied = rx.cmd"
    )


def test_trial_outputs_never_collide(tmp_path):
    env = load_runner(tmp_path)

    def simulate(trial, folder, build, probe):
        assert folder.name == trial["case"]
        return {"strata_s1": folder.name}

    env["simulate"] = simulate
    result = env["reproduce"](
        {"trials": [dict(case=k) for k, _ in ar.TRIALS]},
        tmp_path / "output",
        tmp_path,
        False,
    )
    assert result == {k: {"strata_s1": k} for k, _ in ar.TRIALS}


def test_risk_table_scalar_replay(tmp_path):
    from tools import pact_risk as risk

    doc = ar.ev.read(risk.REPORT)
    pair = next(x for x in doc["pairs"] if x["penalty"] > 0.001)
    ref = pair["base"]["x"]
    row = dict(zip(risk.KEYS, pair["choice"]["x"], strict=True))
    row.update(
        refFore=ref[0],
        initialZ=ref[8],
        refExt=ref[9],
        refRoll=ref[10],
        refPitch=ref[11],
        ref_rise=ref[13],
    )
    for fn in (ar.replay_risk, load_runner(tmp_path)["replay_risk"]):
        assert fn(row, risk.HEADER) == pytest.approx(pair["penalty"], abs=1.0e-6)


def test_authorized_probe(tmp_path):
    path = tmp_path / "tools/pact_rt/send.inc"
    path.parent.mkdir(parents=True)
    (path.parent / "link.hpp").write_text("#pragma once\n", encoding="ascii")
    hook = "        std::copy_n(out.tau_ff.begin(),12,e.authorizedFF.begin());"
    path.write_text(hook + hook)
    with pytest.raises(ValueError):
        ar.instrument_sender(tmp_path)
    path.write_text(hook)
    ar.instrument_sender(tmp_path)
    assert path.read_text().index("authorized.f32") < path.read_text().index(hook)
