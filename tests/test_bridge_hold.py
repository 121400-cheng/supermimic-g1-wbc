"""Bridge authority, frozen Pulse controls, missing-bias ablation and exit outcomes."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

from tools import bridge_hold as h


def saved():
    return json.loads(h.OUT.read_bytes())


def test_sources_and_independent_panel_reduction():
    doc = saved()
    h.verify(doc)
    assert doc["protocol"]["branches"] == 108
    assert not doc["protocol"]["promote"]
    assert len(doc["episodes"]) == 8
    for row in doc["episodes"]:
        for key in h.h.LOADS:
            group = row[key]
            for m, trial in group.items():
                assert trial["active_ms"] <= 25000
                assert trial["active_ms"] + trial["post_meter"]["ticks"] * 2 == 27000
                assert (
                    trial["max_request_ratio"] <= 0.285002
                    and trial["max_ankle_ratio"] <= 0.260002
                )
                assert trial["last_transfer_tick"] <= 500
                assert trial["independent_ms"] == (
                    trial["active_ms"] - trial["end_of_blend_ms"]
                    if trial["end_of_blend_ms"]
                    else 0
                )
                assert trial["success"] == bool(
                    trial["independent_ms"] >= 2000
                    and trial["sustained"]
                    and not trial["meter"]["over_ticks"]
                    and (key == "quiet" or trial["recovered"])
                )
                if m in ("pulse", "brake"):
                    assert trial["independent_ms"] == 0 and not trial["success"]
                if m != "straight":
                    assert trial["rise_ticks"] == 0 and trial["extension_rad"] == 0
    doc["episodes"][0]["pulse"]["load"]["prefix_sha256"]["21500"] = "changed"
    with pytest.raises(ValueError, match="prefix"):
        h.verify(doc)


def test_damping_and_handoff_are_different_endpoints():
    doc = saved()
    for key in h.h.LOADS:
        all_rows = doc["summary"][key]["all"]["arms"]
        assert all_rows["brake"]["failed_after_stop"] == 8
        assert all_rows["pulse"]["stable_last_s"] == 8
        assert (
            all_rows["bridge"]["successful_transfers"]
            > all_rows["pose"]["successful_transfers"]
        )
        assert all_rows["bridge"]["independent_2s"] == 8
        assert all_rows["bridge"]["failed_after_stop"] == 8
        assert all_rows["bridge"]["over_ticks"] == 0
        assert all_rows["bridge"]["independent_ms"]["min"] >= 2000
        assert doc["summary"][key]["remaining"]["arms"]["bridge"]["n"] == 6


def test_interrupts_before_and_after_transfer():
    d = saved()
    assert len(d["negative"]) == 12
    for key, t in d["negative"].items():
        name, ms = key.rsplit("_", 1)
        assert t["active_ms"] == int(ms)
        assert t["reason"] == h.tide.NEGATIVE[name]
        assert t["independent_ms"] == max(0, int(ms) - 22500)
        assert not t["success"] and not t["live"]
        assert (t["last_transfer_tick"] == 500) == (int(ms) > 22500)
        assert t["active_ms"] + 2 * t["post_meter"]["ticks"] == 27000


native = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 fixture"
)


@native
def test_native_quiet_window_abort_and_owner_isolation(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text(
        r"""
#include "bridge_hold/stand.hpp"
#include <cassert>
using namespace supermimic;
struct Foot {float weight=.5f,confidence=1.f,vx=0.f,vy=0.f;};
int main(){
  setenv("ACCORD_ARM","pulse",1);
  setenv("STRATA_ARM","pact",1);
  setenv("LANDING_ARM","tempo",1);
  setenv("LANDING_SCALE","2",1);
  pulse::Trim old;
  setenv("ACCORD_ARM","bridge",1);
  bridge::Stand x;
  Foot f;
  G1LowState s{};
  s.projected_gravity[2]=-1;
  s.q[3]=s.q[9]=.3f;
  G1LowCmd c{};
  c.kp.fill(180);c.kd.fill(9);c.tau_total[3]=1;
  G1RealtimeController::Config cfg{};
  cfg.torque_limit.fill(50);
  for(int t=4900;t<5000;++t)old.collect(s,c,f,t);
  auto tick=[&](int t) {
      G1LowCmd cmd{};
      assert(x.update(cmd,old,s,cfg,t,f));
      return cmd;
  };
  for(int t=10650;t<10750;++t){
      f.confidence=t==10730?.1f:1.f;
      tick(t);
  }
  assert(x.progress==0 && x.samples==19);
  for(int t=10750;t<10881;++t)tick(t);
  assert(x.progress==50 && x.samples==100);
  f.confidence=.1f;
  for(int t=10881;t<10886;++t)tick(t);
  assert(x.retreats==1 && !x.progress && !x.samples && !x.owner_ticks);
  f.confidence=1;
  for(int t=10886;t<11486;++t)tick(t);
  assert(x.progress==500 && x.mix==1 && x.owner_ticks==0);
  const int n=x.pulse_ticks;
  old.qualified=false; // The former owner would now reject the command.
  const auto cmd=tick(11486);
  assert(x.owner_ticks==1 && n==x.pulse_ticks && cmd.kp[3]==360);
  assert(std::abs(cmd.kp[3]*(cmd.q_des[3]-s.q[3])-x.effort[3])<.0001f);
}
""",
        encoding="ascii",
    )
    exe = tmp_path / "native"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-I",
            "tools",
            "-I",
            "cpp_deploy/include",
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


@native
@pytest.mark.skipif(
    os.getenv("BRIDGE_HOLD_REPLAY") != "1",
    reason="Historical Cadence, Relay and MuJoCo fixtures",
)
def test_exact_replay():
    with tempfile.TemporaryDirectory(prefix="bridge-replay-", dir="/tmp") as tmp:
        folder = Path(tmp)
        with h.scenes(folder):
            panel = h.fixtures()
            h.simulate(folder, h.compile_bench(folder), panel)
            assert h.report(h.study(folder, panel)) == saved()
