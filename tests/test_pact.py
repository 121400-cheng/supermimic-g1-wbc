"""Independent checks on the increment model, paired trials and reports."""

from pathlib import Path
import shutil
import subprocess
from copy import deepcopy
import numpy as np
import pytest
from tools import (
    eval_pact as ev,
    pact_geometry as geom,
    pact_contact as pc,
    pact_loss as loss,
)


def test_new_cases_and_replays():
    src = ev.REVIEW / "summary.json"
    if not src.exists():
        src = ev.ROOT / "matrix.json"
    if not src.exists():
        pytest.skip("Pact matrix")
    p = ev.read(src)["protocol"]
    assert p["screen"] == ev.SCREEN and p["arms"] == list(ev.ARMS)
    prior = set()
    for f in ("summary", "arrival"):
        prior.update(
            r["course"]
            for r in ev.read(Path("review/g1-strata") / (f + ".json"))["protocol"][
                "cases"
            ]
        )
    new = [c for c in p["cases"] if c["group"] in ev.GROUPS]
    assert len(new) == 25 and {c["course"] for c in new}.isdisjoint(prior)
    assert {c["case"] for c in p["cases"] if c["group"] == "regression"} == set(ev.BACK)
    for w, o, _ in ev.ROUTES:
        cases = [r for r in new if r["course"] == f"gap{w}_offset{o}"]
        assert len(cases) == 5 and {r["group"] for r in cases} == set(ev.GROUPS)


def test_receiver_authority_and_clock():
    from test_strata import arrival_fixture

    p, d = arrival_fixture()
    d.update(txActive=(d["stage"] > 0).astype(int), txVeto=np.zeros(5))
    for k in "hka":
        d["raw_" + k] = d["send_" + k].copy()
    result = pc.link(p, d, "duplex")
    assert result["tx_changed"] == 0 and result["corrected"] == 3
    assert result["after_high"] == result["forced600"] + result["avoidable600"]
    d["raw_k"][:] = 0
    with pytest.raises(ValueError):
        pc.link(p, d, "duplex")


def test_missing_or_censored_dynamics():
    assert geom.at_eta({}, "x", "y") is None
    assert geom.at_eta({"x": None, "y": {}}, "x", "y") is None
    summary = geom.shift_stats([None])
    assert summary["all"]["n"] == 0 and summary["all"]["model_mae_mm"] is None


def test_matching_contracts():
    if not pc.OUT.exists() or not geom.OUT.exists():
        pytest.skip("Pact records")
    d, g = ev.read(pc.OUT), ev.read(geom.OUT)
    assert geom.stats(g["rows"]) == g["summary"]
    assert not d["promote"]
    ix = {(r["case"], r["seed"]) for r in g["rows"]}
    assert ix == {(r["case"], r["seed"]) for r in d["rows"] if r["group"] in ev.GROUPS}
    x = deepcopy(g["rows"])
    x[-1] = x[0]
    with pytest.raises(ValueError):
        geom.stats(x)


def test_scheduled_loss_controls():
    if not loss.OUT.exists():
        pytest.skip("Timing injection records")
    r = ev.read(loss.OUT)
    assert r["stats"] == loss.matched(r["rows"], r["schedule"])
    assert all(x["lost"] == 160 for x in r["stats"]["loss"].values())
    q = deepcopy(r["rows"])
    q[-1]["lost"] -= 1
    with pytest.raises(ValueError):
        loss.matched(q, r["schedule"])


# Full, dense KKT solve as a reference independent of the C++ Schur solver.
@pytest.mark.skipif(
    not shutil.which("g++") or not ev.ROOT.exists(), reason="Linux native fixture"
)
def test_full_body_projection(tmp_path):
    mj = pytest.importorskip("mujoco")
    root = Path(mj.__file__).parent
    model = ev.ROOT / "gap213_offset109.mjb"
    m = mj.MjModel.from_binary_path(str(model))
    source = tmp_path / "dynamics.cpp"
    source.write_text(r"""
#include <cmath>
#include <array>
#include <iostream>
#include <iomanip>
#include <string>
namespace tide {
constexpr int sagittal[]{0,3,4};
struct Node {double p;};
std::array<Node,2> basis(double t,double r){
    double a=std::min(1.,std::max(0.,t/r));
    return {Node{a},Node{0.}};
}
}
#include "contact.hpp"
struct Metadata{std::array<std::string,29> joint_names;};
struct Motor {
    std::array<double,3> at(double t) const {
        double v=.006*(1.-std::cos(40.*t));
        return {v,-1.2*v,v*.1};
    }
};
int main(int argc,char** argv){
    if(argc!=2)return 2;
    Metadata meta;
    for(auto& j:meta.joint_names)std::cin>>j;
    pact::robot.load(argv[1],meta);
    std::array<float,29> q{},kp,kd;kp.fill(40);kd.fill(2);
    q[3]=.375f;q[9]=.5f;
    for(int side:{0,1}){
        pact::Linearization a;
        if(a.prepare(q,kp,kd,side,0.,0.,0.))return 3;
        if(!a.prepare(q,kp,kd,side,0.,0.,1.))return 4;
        const auto r=a.solve(Motor{},8.,.072,.017,.008,-.006,.8);
        if(r.residual>1.e-10)return 5;
        for(int i=1;i<=r.steps;i++)std::cout<<std::setprecision(17)<<r.pelvis[i]<<" "<<r.foot[i]<<" "<<r.lateral[i]<<" "<<r.force<<"\n";
    }
}""")
    exe = tmp_path / "check"
    lib = next(root.glob("libmujoco.so*"))
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            "-Itools/pact_rt",
            "-I" + str(root / "include"),
            str(source),
            str(lib),
            "-Wl,-rpath," + str(root),
            "-o",
            str(exe),
        ],
        check=True,
    )
    joints = " ".join(m.joint(i).name.split("/")[-1] for i in range(1, 30))
    output = subprocess.run(
        [exe, model], check=True, capture_output=True, input=joints, text=True
    )
    actual = np.fromstring(output.stdout, sep=" ").reshape(2, 50, 4)
    data = mj.MjData(m)
    data.qpos[7:] = 0.0
    data.qpos[10] = 0.375
    data.qpos[16] = 0.5
    mj.mj_forward(m, data)
    H = np.empty((35, 35))
    mj.mj_fullM(m, data, H)
    dt = 0.004
    K = np.r_[np.zeros(6), np.full(29, 40.0)]
    D = K / 20
    H += np.diag(dt * (D + dt * K))

    def ankle(foot):
        b = m.body(
            "robot/" + ("left" if foot == 0 else "right") + "_ankle_roll_link"
        ).id
        point = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(
            [0.035, 0.0, -0.04]
        )
        jac = np.zeros((6, 35))
        mj.mj_jac(m, data, jac[:3], jac[3:], point, b)
        return jac

    for side in (0, 1):
        swing = np.array([0, 3, 4]) + 6 + 6 * side
        other = np.array([0, 3, 4]) + 6 + 6 * (1 - side)
        height = ankle(side)[2]
        height[swing] = 0
        J = np.vstack((ankle(1 - side)[:5], np.eye(35)[swing]))
        kkt = np.block([[H, -J.T], [J, np.zeros((8, 8))]])
        x = np.zeros(35)
        v = np.zeros(35)
        ref = np.zeros(35)
        peak = 0.0
        for n in range(50):
            time = dt * (n + 1)
            factor = np.clip((time - 0.012) / 0.072, 0.0, 1.0)
            ref[other] = factor * np.array([0.0085, -0.017, 0.0085])
            ref[19:21] = factor * np.array([0.008, -0.006])
            target = np.r_[
                np.zeros(5),
                0.006 * (1 - np.cos(40 * time)) * np.array([1.0, -1.2, 0.1]),
            ]
            rhs = np.r_[
                dt * (K * (ref - x - dt * v) - D * v), (target - J @ x) / dt - J @ v
            ]
            sol = np.linalg.solve(kkt, rhs)
            peak = max(peak, abs(sol[37]) / dt)
            v += sol[:35]
            x += v * dt
            np.testing.assert_allclose(
                actual[side, n, :3], [x[2], height @ x, x[1]], atol=1e-10, rtol=1e-8
            )
        np.testing.assert_allclose(actual[side, -1, 3], peak, atol=1e-8)


def test_support_truth_is_causal_and_needs_current_load():
    from tools.pact_bearing import bearing

    force = np.array([62.0, 62.0, 62.0, 62.0, 60.0, 61.0, 61.0, 61.0, 61.0, 61.0])
    flag = np.ones(10)
    flag[6] = 0
    actual = bearing(flag, force)
    np.testing.assert_array_equal(actual, [0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
    for i in range(len(flag)):
        np.testing.assert_array_equal(actual[:i], bearing(flag[:i], force[:i]))


def test_offline_review_integrity():
    from tools import pact_review as review

    if not (ev.REVIEW / "summary.json").is_file():
        pytest.skip("Offline report not generated")
    files = {k: (ev.REVIEW / k).read_bytes() for k in review.INPUTS + review.EXTRA}
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    for key in ("geometry.json", "bearing.json", "comparison.gif", "scores.csv"):
        with pytest.raises(ValueError, match="Changed evidence"):
            review.render(dict(files, **{key: files[key] + b" "}))


def test_switched_support_heldout_and_regression():
    from tools import pact_challenge as challenge, pact_release as switched

    if not challenge.OUT.exists():
        pytest.skip("Switched support results")
    study, regression = ev.read(switched.OUT), ev.read(challenge.OUT)
    assert study["patched_sources"] == regression["patched_sources"]
    assert study["repeated"] and regression["repeated"]
    primary = study["rows"]
    combined = primary + regression["rows"]
    assert len(combined) == len({(r["case"], r["seed"]) for r in combined}) == 80
    for arm in ("contact", "release"):
        changed = [
            (x[arm]["start"], x["strata"]["start"])
            for x in primary
            if x[arm]["start"]
            and x["strata"]["start"]
            and x[arm]["start"]["signature"] != x["strata"]["start"]["signature"]
        ]
        result = study["stats"][arm]
        assert len(changed) == result["changed"]
        for x, y in changed:
            for v in (x, y):
                assert -1e-10 <= v["duty"] <= 1.0 + 1e-10
                assert abs(v["duty"] * 50 - round(v["duty"] * 50)) < 1e-6
        residual = [
            (x["height"] - y["height"]) - (x["lift"] - y["lift"]) for x, y in changed
        ]
        assert np.mean(np.abs(residual)) == pytest.approx(result["mae"])
    assert all(
        all(r[a][key] == r["strata"][key] for key in challenge.KEYS)
        for r in regression["rows"]
        if r["group"] == "nongap"
        for a in ("contact", "release")
    )
    for group, block in regression["stats"].items():
        pairs = [r for r in regression["rows"] if r["group"] == group]
        assert len(pairs) == (4 if group == "nongap" else 26)
        for arm in challenge.ARMS:
            falls = {i for i, r in enumerate(pairs) if r[arm]["fall"]}
            old = {i for i, r in enumerate(pairs) if r["strata"]["fall"]}
            assert len(falls - old) == block[arm]["added_falls"]
