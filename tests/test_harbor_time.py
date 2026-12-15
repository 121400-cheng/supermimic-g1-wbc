"""Harbor timing gates work with the archived SIL receipts and standard C++20."""

import json
import shutil
import subprocess
import sys

import pytest

from tools import harbor_time_review as rt


def test_harbor_timing_receipts():
    data = rt.review()
    assert data == json.loads((rt.OUT / "time_summary.json").read_bytes())
    f = data["fixed"]
    assert f["pairs"] == 12 and f["total_lanes"] == 36 and f["projected_lanes"] == 29
    for m in rt.MODES:
        assert f["planning_us"][m]["cpu"]["n"] == 12 * f["projected_lanes"]
        for group in ("busy", "live", "spot"):
            arm = data[group][m]
            assert arm["misses"] == sum(arm["late"].values())
            assert arm["posts"] == arm["unread"] + arm["admitted"] + sum(
                arm["drop_codes"]
            )
            assert (
                arm["adopted_alternate"] <= arm["ready"] <= arm["raced"] <= arm["posts"]
            )


def test_cpu_only_sweep_has_no_wait_and_no_deadline_change():
    assert rt.budget(4_000_000, 4_000_001) == "primary"
    assert rt.budget(4_000_001, 5_999_999) == "paired"
    assert rt.budget(10_000_000, None) == "primary"
    assert rt.budget(10_000_000, 50, 1) == "expired"
    assert rt.budget(10_000_001, 20_000) == "expired"


def test_exact_deadline_and_stale_authority():
    row = dict(
        drop=0,
        age_ms=10,
        wall_ms=10.0,
        primary_bad=False,
        preferred=True,
        raced=True,
        ready=True,
        refused=False,
    )
    rt.verify_event(row)
    for change in (
        dict(wall_ms=10.000001),
        dict(age_ms=12),
        dict(primary_bad=True),
        dict(raced=False),
        dict(ready=False),
        dict(refused=True),
    ):
        with pytest.raises(ValueError):
            rt.verify_event({**row, **change})
    rt.verify_event({**row, "wall_ms": 10.000001, "drop": 2})


def test_missing_repeat_and_wrong_order_are_rejected():
    data = json.loads((rt.OUT / "time_fixed.json").read_bytes())
    parent = json.loads(rt.PARENT.read_bytes())
    row = next(r for r in data["rows"] if r["mode"] == "fast")
    row["probe"][2][4] ^= 1
    with pytest.raises(ValueError, match="ABBA"):
        rt.review_fixed(data, parent)
    row["probe"].pop()
    with pytest.raises(ValueError, match="Missing repeats"):
        rt.review_fixed(data, parent)


def test_live_receipt_must_cover_every_tick_and_work_interval():
    data = json.loads((rt.OUT / "time_live.json").read_bytes())
    parent = json.loads(rt.PARENT.read_bytes())
    results = rt.review_live(data, parent)
    assert all(s["episodes"] == 12 for s in results.values())
    row = data["rows"][0]
    row["late"]["cpu"] += 1
    with pytest.raises(ValueError, match="Missing late"):
        rt.review_live(data, parent)
    row["late"]["cpu"] -= 1
    row["timing_us"]["deadline"]["over"] += 1
    row["late"]["cpu"] += 1
    with pytest.raises(ValueError, match="summary drift"):
        rt.review_live(data, parent)
    row["timing_us"]["deadline"]["over"] -= 1
    row["late"]["cpu"] -= 1
    req = next(e for r in data["rows"] for e in r["requests"] if "drop" in e)
    req["read_us"] += 1_000_000
    with pytest.raises(ValueError, match="clock mismatch"):
        rt.review_live(data, parent)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_pair_guard_and_deferred_numeric_tape(tmp_path):
    binary = tmp_path / "timing"
    source = r"""
#include "tools/harbor_rt/timing.hpp"
#include "tools/pulse_rt/mailbox.hpp"
#include <cassert>
#include <iomanip>
#include <sstream>
using namespace harbor_time;
struct Response {
    using Path=std::array<double,6>;
    static inline int count{};
    Response(double,double,double,const Path&) {++count;}
};
struct Job {
    Tag tag{};
    std::atomic<bool>* gate{};
    void solve() noexcept {if(gate)gate->wait(false);}
};
void mailbox_test(){
    // Freeze the second worker until the primary-only decision is complete.
    std::atomic<bool> gate{};
    pulse::Mailbox<Job> secondary;
    secondary.start([]{});
    const Tag first{11,417,false},next{12,417,false};
    auto* pending=secondary.writable();
    *pending={{11,417,true},&gate};
    secondary.post(true);
    assert(!secondary.read() && !secondary.writable());
    const auto* snapshot=secondary.read();
    gate.store(true);
    gate.notify_one();
    while(!secondary.read())std::this_thread::yield();
    assert(!snapshot && !secondary.writable());
    const auto fence=Clock::now();
    assert(!pair(next,next,secondary.read()->tag,fence,fence,true));
    secondary.release();
    assert(!secondary.read() && secondary.writable());
    *secondary.writable()={{12,417,true},nullptr};
    secondary.post(true);
    while(!secondary.read())std::this_thread::yield();
    assert(!pair(next,first,secondary.read()->tag,fence,fence,true));
    assert(pair(next,next,secondary.read()->tag,fence,fence,true));
    secondary.release();
}
int main(){
    mailbox_test();
    setenv("HARBOR_TIME","stale",1);
    bool blocked=false;
    try{ Settings unsafe(true); }catch(const std::invalid_argument&){blocked=true;}
    assert(blocked);
    using namespace std::chrono_literals;
    const auto edge=Clock::now();
    const Tag request{11,417,false},alt{11,417,true};
    assert(pair(request,request,alt,edge,edge,true));
    assert(!pair(request,request,alt,edge+1ns,edge,true));
    assert(!pair(request,request,alt,edge,edge,false));
    assert(!pair(request,Tag{10,417,false},alt,edge,edge,true));
    assert(!pair(request,request,Tag{11,416,true},edge,edge,true));
    assert(!pair(request,request,Tag{10,417,true},edge,edge,true));
    assert(!pair(request,request,request,edge,edge,true));
    LocalPaths<Response> cache;
    optimized=true;
    Response::Path path{};
    cache.get(.2,8.,.061,path);
    cache.get(.2,8.,.061,path);
    assert(Response::count==1);
    path[5]=-0.;
    cache.get(.2,8.,.061,path);
    cache.get(.2,9.,.061,path);
    assert(Response::count==3);
    std::ostringstream a,b;
    a<<std::setprecision(10); b<<std::setprecision(10);
    Tape direct(a,2,false),queued(b,2,true);
    for(auto* log:{&direct,&queued}){
        for(int i=0;i<2;++i)
            *log<<~std::uint64_t(i)<<','<<-3<<','<<.0123456789<<','<<bool(i)<<','<<-0.0f<<'\n';
    }
    assert(b.str().empty());
    queued.flush(2);
    assert(a.str()==b.str());
    bool rejected=false;
    try{ queued<<1; }catch(const std::exception&){rejected=true;}
    assert(rejected);
    std::ostringstream c;
    Tape short_row(c,2,true);
    short_row<<3<<','<<2<<'\n';
    rejected=false;
    try{ short_row<<4<<'\n'; }catch(const std::logic_error&){rejected=true;}
    assert(rejected);
}
"""
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-pthread",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(rt.ROOT),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ],
        input=source,
        text=True,
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
