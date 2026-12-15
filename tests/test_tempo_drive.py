"""Check short-horizon torque correction and historical replay boundaries."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import tempo_drive as rig


def document():
    return json.loads(rig.REPORT.read_bytes())


def test_heldout_disjoint_from_calibration():
    d = document()
    training = [
        r["rise_ms"]
        for r in json.loads(rig.old.REPORT.read_bytes())["rows"]
        if r["rise_ms"] != 68
        and r["profile"] in ("dynamic", "jitter", "loaded")
        and r["background"] != "periodic_policy"
    ]
    assert len(training) == d["training"]["n"] == 120
    assert not set(rig.RISES) & set(training)
    assert not set(rig.SHAPES.values()) & set(rig.old.SHAPES.values())
    assert not set(rig.POSTURES) & set(rig.tide.POSTURES)
    assert not set(rig.ROUTES) & set(rig.old.ROUTES)
    assert (
        d["training"]["selected"]
        == min(d["training"]["history"], key=lambda t: t["objective"])["params"]
    )
    assert d["training"]["frozen"]["n"] == 120
    rows = d["rows"]
    keys = [
        (r["pose"], r["shape"], r["rise_ms"], r["profile"], r["background"])
        for r in rows
    ]
    assert len(set(keys)) == len(rows) == 450
    for rise in rig.RISES:
        for shape, (a, b) in rig.SHAPES.items():
            seq = rig.reference(rise, shape)
            m = rise // 2
            np.testing.assert_allclose(seq[[m, m + 24], :, 0], [a, b], atol=1.0e-12)
            np.testing.assert_allclose(seq[[0, m, m + 24], :, 1:], 0, atol=1.0e-12)
            assert not seq[m + 86 :].any()


def test_bindings_and_paired_recalculation():
    d = document()
    assert rig.digest(rig.HEADER) == d["header_sha256"]
    assert rig.digest(Path(rig.__file__)) == d["source_sha256"]
    for name, sha in d["sources"].items():
        assert not Path(name).is_absolute()
        assert rig.digest(rig.ROOT / name) == sha
    assert d["summary"] == rig.summarize(d["rows"])
    for row in d["rows"]:
        if row["profile"] == "ideal":
            assert row["tempo"] == row["landing"]
        for k in rig.ARMS:
            score = row[k]
            assert score["max_step_nm"] <= 0.600001
            assert all(
                a <= b + 1.0e-6
                for a, b in zip(
                    score["feedforward_peak_nm"],
                    d["caps_nm"]
                    if k == "tempo" and row["budget_ms"]
                    else d["ideal_caps_nm"],
                    strict=True,
                )
            )
            assert score["pd_clipped"] == score["motor_clipped"] == 0
    paired = d["summary"]["nonideal"]
    diff = paired["tempo_vs_landing"]
    assert (
        paired["tempo"]["cap_joint_ticks"] == paired["tempo"]["high_joint_ticks"] == 0
    )
    assert paired["landing"]["cap_joint_ticks"] > 0
    assert paired["tempo"]["worst_last_sent_nm"] <= 0.000401
    assert paired["tempo"]["last_installed_nm"] < paired["landing"]["last_installed_nm"]
    assert paired["tempo"]["release_lead_ms"] >= 2
    assert diff["tracking_rmse_mrad"]["mean"] < 0.1
    assert diff["tracking_rmse_mrad"]["higher"] > 0
    assert diff["return_rmse_mrad"]["mean"] < 0
    assert paired["tempo"]["own_cap_joint_ticks"] > 0
    assert (
        paired["tempo"]["own_cap_joint_ticks"]
        > paired["landing"]["own_cap_joint_ticks"]
    )
    assert diff["installed_rmse_mrad"]["higher"] == paired["n"]
    assert diff["last_installed_nm"]["higher"] > 0
    assert diff["delivered_reset_step_nm"]["lower"] == paired["n"]
    assert paired["tempo"]["worst_delivered_max_step_nm"] > d["slew_nm"]
    assert d["timing"]["n"] == 4760


def test_historical_policy_and_installation_clocks():
    if not rig.HIST.exists() or not rig.CAPTURE.exists():
        pytest.skip("requires historical simulation archives")
    signals, transport, paths = rig.history()
    assert paths == document()["history"]
    for i, delay in enumerate(transport):
        rx = rig.tide.span.received(delay)
        assert np.max(np.diff(rx)) > 1 and np.any(np.diff(rx) == 0)
        regular = signals[i, "periodic_policy"]
        queued = signals[i, "queued_policy"]
        assert regular.shape == queued.shape == (500, 4)
        assert queued[:, 0].mean() > regular[:, 0].mean()
        for values in (regular, queued):
            assert np.abs(values[:, 1:]).max() == pytest.approx(0.18)
            assert not values[0, 1:].any()


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="requires Linux C++20 probe",
)
def test_cpp_guards_and_exact_native_counterfactual():
    d = document()
    model = rig.tide.previous()["geometry"]
    with rig.engine() as dll:
        rows = list(rig.heldout(d["geometry"], [np.full(500, 4), np.full(500, 4)]))
        fixed = [
            r
            for r in rows
            if r[0]["background"] == "stationary" and r[0]["profile"] != "jitter"
        ]
        blank = {(i, "stationary"): np.zeros((500, 4)) for i in range(2)}
        data = rig.old.pack(model, fixed, rig.SHAPES, blank)
        ticks = np.zeros(119)
        assert dll.guards(data[0], ticks, 1) == 0
        candidate = rig.old.run(dll, "landing", data)
        baseline = rig.old.run(dll, "background", data)
    offset = 0
    expected = [
        r
        for r in d["rows"]
        if r["background"] == "stationary" and r["profile"] != "jitter"
    ]
    for row, job in zip(expected, fixed, strict=True):
        tag, _, _, target, delay = job
        segment = slice(offset, offset + len(target))
        offset += len(target)
        actual = rig.tide.evaluate(
            candidate[segment],
            baseline[segment],
            target,
            tag,
            rig.tide.span.received(delay),
            model["kd"],
        )
        if tag["budget_ms"]:
            clip = candidate[segment, 1:9:3]
            end = tag["preload"] + (tag["rise_ms"] + 172) // 2
            assert np.max(abs(np.diff(clip, axis=0))) <= 0.600001
            assert np.all(clip[end - 1 :] == 0)
            remaining = np.arange(0, 20, 2)
            assert np.all(
                abs(clip[end - 1 - remaining // 2])
                <= 0.00005 * remaining[:, None] ** 3 + 1e-7
            )
        for k, v in actual.items():
            assert row["tempo"][k] == pytest.approx(v, abs=1.0e-8)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="requires Linux C++20 probe",
)
def test_exact_clock_limits_reject_and_clear_stale_state(tmp_path):
    import subprocess

    cpp = tmp_path / "clocks.cpp"
    cpp.write_text(r"""
#include "tempo_rt/drive.hpp"
#include <cassert>
#include <limits>
int main(){
    using Joint=std::array<float,12>;
    supermimic::G1RealtimeController::Config cfg{};
    cfg.kp.fill(100.f); cfg.kd.fill(2.f); cfg.torque_limit.fill(80.f);
    std::array<float,116> x{};
    x[112]=1.f;
    x[3]=x[27]=.7f;
    std::array<double,6> path{0.,.022,0.,0.,.022,0.};
    const auto f=tide::basis(.020,.068);
    Joint empty{},q{},dq{},ddq{};
    q[3]=float(f[0].p*path[1]); dq[3]=float(f[0].v*path[1]); ddq[3]=float(f[0].a*path[1]);
    tempo::Drive drive;
    auto step=[&](float age,float bus,float policy,double time=20.){
        x[111]=age; x[115]=policy;
        return drive.step(x,cfg,bus,q,dq,ddq,true,path,68.,time);
    };
    const auto first=step(20,12,47.99);
    assert(first!=empty);
    for(int i=0;i<8;++i){
        switch(i){
            case 0:assert(step(20,12.01,12)==empty);break;
            case 1:assert(step(20.01,1,8)==empty);break;
            case 2:assert(step(0,20.01,4)==empty);break;
            case 3:assert(step(12,20,40)==empty);break;
            case 4:assert(step(0,8,8,-2.)==empty);break;
            case 5:assert(step(0,8,8,240.)==empty);break;
            case 6:assert(step(8,8,std::numeric_limits<float>::quiet_NaN())==empty);break;
            case 7:q[9]=q[3];assert(step(0,8,8)==empty);q[9]=0;break;
        }
        assert(step(20,12,47.99)==first);
    }
    drive.reset();
    assert(step(20,12,20)==first);
    assert(step(12,20,39.99)!=empty);
}
""")
    exe = tmp_path / "probe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O1",
            "-I",
            rig.ROOT / "tools",
            "-I",
            rig.ROOT / "cpp_deploy/include",
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True, cwd=tmp_path)
