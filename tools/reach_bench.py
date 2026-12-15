"""Pin and time both Reach control paths at the actual C++ step boundary."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
from tools import eval_reach as ev
from tools import span_bench as base
from tools.step_data import check, sha
from tools.servo_stress import require

REPORT = ev.REVIEW / "bench.json"
GROUPS = ("primary", "dynamic")
ARMS = ("tide", "reach")
WRAPPER = r"""
#pragma once
#include "control_reach.hpp"
#include <chrono>
#include <fstream>
#include <sched.h>
#include <sys/resource.h>
namespace reach_probe {
using Clock=std::chrono::steady_clock;
using Control=reach::Control;
using Cmd=supermimic::G1LowCmd;
using Config=supermimic::G1RealtimeController::Config;
using State=supermimic::G1LowState;
using Effect=reach::Effect;
using Row=std::array<uint64_t,8>;
static_assert(Clock::is_steady && sizeof(Row)==64);
template<class T> inline void consume(const T& x) {
    asm volatile("" : : "m"(x) : "memory");
}
class Paired {
    Control tide_a,tide_b,reach_a,reach_b;
    std::ofstream out;
    int cpu_;
    struct rusage before_{};
    std::string resource;
public:
    Paired(const std::string& mode,const std::string& path):
        tide_a("tide"+mode.substr(mode.find('@'))),tide_b("tide"+mode.substr(mode.find('@'))),
        reach_a(mode),reach_b(mode),out(path+".times",std::ios::binary),
        cpu_(sched_getcpu()),resource(path+".switches"){
        out.exceptions(std::ios::badbit|std::ios::failbit);
        if(mode.rfind("reach@",0)!=0 || cpu_<0) throw std::runtime_error("Expected Reach");
        getrusage(RUSAGE_THREAD,&before_);
    }
    ~Paired(){
        struct rusage now{};
        getrusage(RUSAGE_THREAD,&now);
        std::ofstream(resource)<<cpu_<<" "<<now.ru_nivcsw-before_.ru_nivcsw<<" "<<now.ru_nvcsw-before_.ru_nvcsw<<"\n";
    }
    void reset() noexcept {tide_a.reset();tide_b.reset();reach_a.reset();reach_b.reset();}
    Effect step(const State& s,Cmd& cmd,const Config& cfg,const std::array<float,999>& packet,
                uint64_t tick,uint64_t source,bool authorized) {
        if(sched_getcpu()!=cpu_) throw std::runtime_error("CPU migrated");
        Cmd ta=cmd,tb=cmd,rb=cmd;
        Row row{};
        auto run=[&](Control& ctl,Cmd& command,int i){
            consume(s); consume(command);
            const auto a=Clock::now();
            const auto result=ctl.step(s,command,cfg,packet,tick,source,authorized);
            consume(command); consume(result);
            const auto b=Clock::now();
            row[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
            return result;
        };
        // ABBA micro-repetitions. Four independent stateful controllers;
        // only the first Reach command enters the virtual plant.
        const auto u=run(tide_a,ta,0);
        const auto v=run(reach_a,cmd,1);
        const auto w=run(reach_b,rb,2);
        const auto z=run(tide_b,tb,3);
        auto mask=[](const Effect& e)->uint64_t{
            return (e.applied_hit+1) | (e.plan.stage<<2) | (e.plan.rejected<<4)
                | ((e.early.hit+1)<<7) | ((e.adaptive.hit+1)<<9)
                | ((e.stance>0)<<11) | ((e.waist>0)<<12) | ((e.near && e.enabled)<<13);
        };
        if(ta.q_des!=tb.q_des || ta.tau_ff!=tb.tau_ff || ta.tau_total!=tb.tau_total ||
           cmd.q_des!=rb.q_des || cmd.tau_ff!=rb.tau_ff || cmd.tau_total!=rb.tau_total ||
           mask(u)!=mask(z) || mask(v)!=mask(w))throw std::runtime_error("Repeat mismatch");
        row[4]=mask(u);row[5]=mask(v);row[6]=tick;
        const auto start=Clock::now(); const auto end=Clock::now();
        row[7]=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        out.write(reinterpret_cast<const char*>(row.data()),sizeof(Row));
        return v;
    }
};
}
"""


def build(temp):
    for key in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/arc_rt",
        "tools/span_rt",
        "tools/span_future",
        "tools/tide_rt",
        "tools/tide_pose",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        dst = temp / key
        dst.parent.mkdir(exist_ok=True)
        dst.symlink_to(Path(key).resolve(), target_is_directory=True)
    rt = Path("tools/reach_rt")
    dest = temp / rt
    shutil.copytree(rt, dest)
    file = dest / "CMakeLists.txt"
    cmake = file.read_text()
    token = '"Reflex reflex_;" "reach::Control reflex_;"'
    require(cmake.count(token) == 1, "Missing wrapper hook")
    cmake = cmake.replace(
        token,
        '"Reflex reflex_;" "reach_probe::Paired reflex_;"\n  "reflex_(mode)" "reflex_(mode,path)"',
    )
    token = "control_reach.hpp"
    require(cmake.count(token) == 1, "Missing include hook")
    file.write_text(cmake.replace(token, "probe.hpp"))
    (dest / "probe.hpp").write_text(WRAPPER, encoding="ascii")
    subprocess.run(
        ["bash", dest / "build.sh", temp / "build"],
        check=True,
        env={**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": "3"},
        timeout=160,
    )
    (temp / "g1_span_sim").symlink_to(temp / "build/g1_reach_sim")
    return sha(file)


def observations(temp):
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    require(doc["complete"], "Unfinished matrix")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for name, h in spec["protocol"]["sources"].items():
        check(Path(name), h)
    lookup = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    schedule = ev.pv.old.timings()
    cases = [r for r in ev.matrix() if r["group"] in GROUPS]
    require(len(cases) == 10, "Unexpected matched cases")
    for c in cases:
        name = c["course"] + ".mjb"
        shutil.copyfile(root / name, temp / name)
        check(temp / name, spec["scenes"][c["course"]]["sha256"])
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    for seed in ev.SEEDS:
        actor = "reach_" + seed
        (temp / actor).mkdir()
        name = "relay_" + seed
        dest = temp / (name + ".onnx")
        shutil.copyfile(Path("runs/g1_relay/models") / name / "perceptive.onnx", dest)
        check(dest, spec["protocol"]["models"][name])
    return cases, schedule, spec, lookup


def collect(temp):
    cases, schedule, spec, lookup = observations(temp)
    probe = build(temp)
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[-1]
    manifest = []
    before = base.snapshot(cpu)
    start = time.monotonic()
    try:
        os.sched_setaffinity(0, {cpu})
        for seed in ev.SEEDS:
            actor = "reach_" + seed
            for c in cases:
                row = ev.prior_stage.prior_stage.execute(
                    temp, temp, actor, c, schedule, spec["scenes"]
                )
                old = lookup[actor, row["case"]]
                for h in ev.HASHES.values():
                    require(row[h] == old[h], "Instrumented run changed " + h)
                diag = temp / row["diag"]
                pin, invol, vol = map(
                    int, Path(str(diag) + ".switches").read_text().split()
                )
                require(pin == cpu, "Unpinned replay")
                path = Path(str(diag) + ".times")
                require(
                    path.stat().st_size == 64 * old["ticks"], "Missing controller calls"
                )
                manifest.append(
                    dict(
                        actor=actor,
                        case=row["case"],
                        group=c["group"],
                        ticks=row["ticks"],
                        involuntary=invol,
                        voluntary=vol,
                        diag=row["diag"],
                        sha256={h: row[h] for h in ev.HASHES.values()},
                    )
                )
                print(len(manifest), row["case"], row["ticks"], flush=True)
    finally:
        os.sched_setaffinity(0, set(allowed))
    after = base.snapshot(cpu)
    busy = {
        k: 1 - (after[k][1] - before[k][1]) / (after[k][0] - before[k][0])
        for k in ("all", "pin")
    }
    data = dict(
        episodes=manifest,
        cmake_sha256=probe,
        host=dict(
            pinned_cpu=cpu,
            logical_cpus=len(allowed),
            elapsed_s=time.monotonic() - start,
            load_1m_before=before["load_1m"],
            load_1m_after=after["load_1m"],
            busy=busy,
            wsl="microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower(),
            cpu_model=next(
                line.split(":", 1)[-1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
        ),
    )
    (temp / "manifest.json").write_text(json.dumps(data))
    return data


def masks(table):
    require(
        table.ndim == 2 and table.shape[1] == 8 and len(table) > 0,
        "Invalid timing trace",
    )
    u, v = table[:, 4], table[:, 5]
    for m in (u, v):
        require(
            np.all(m < 16384)
            and all(np.all(((m >> off) & 3) < 3) for off in (0, 7, 9))
            and np.all(((m >> 4) & 7) <= 5),
            "Invalid controller state",
        )
    adaptive = (u >> 9) & 3
    early = (v >> 7) & 3
    require(
        np.array_equal(u & 0x2780, v & 0x2780),
        "Shared alarms or authorization diverged",
    )
    require(
        np.array_equal(u & 3, adaptive)
        and np.array_equal(v & 3, np.where(adaptive, adaptive, early)),
        "Alarm selection diverged",
    )

    def accepted(m):
        return ((m & 3) != 0) & (((m >> 4) & 7) == 0) & (((m >> 2) & 3) == 1)

    a, b = accepted(u), accepted(v)
    alarm = ((u | v) & 3) != 0
    return dict(
        all=np.ones(len(v), bool),
        either_alarm=alarm,
        both_accepted=a & b,
        tide_accepted=a,
        reach_accepted=b,
        early_only=(adaptive == 0) & (early > 0),
        reach_active=(v & 12) > 0,
        stance_or_waist=(v & 0x1800) > 0,
        permit=(v & 0x2000) > 0,
        quiet=((u | v) & 15) == 0,
    )


def timing(rows, reverse=None):
    if len(rows) == 0:
        return None
    ta, ra, rb, tb = rows[:, :4].astype(np.int64).T
    if reverse is None:
        a = np.concatenate((ta, tb))
        b = np.concatenate((ra, rb))
    else:
        a, b = (tb, rb) if reverse else (ta, ra)
    q = np.percentile(b - a, [50, 95, 99], method="nearest")
    return dict(
        ticks=len(rows),
        tide=base.stats(a),
        reach=base.stats(b),
        paired_change_ns=dict(zip(("p50", "p95", "p99"), map(int, q), strict=True)),
    )


def trace(temp, episode):
    diag = temp / episode["diag"]
    check(diag, episode["sha256"]["diag_sha256"])
    x = np.fromfile(str(diag) + ".times", dtype="<u8").reshape(-1, 8)
    require(
        len(x) == episode["ticks"] and np.array_equal(x[:, 6], np.arange(len(x))),
        "Missing tick",
    )
    columns = (
        "tick trigger stage skip long_hit adaptive stance waist near enabled".split()
    )
    with diag.open() as src:
        header = src.readline().rstrip().split(",")
        floats = np.loadtxt(
            src, delimiter=",", usecols=[header.index(k) for k in columns], ndmin=2
        ).T
    tick, hit, stage, skip, early, adaptive, stance, waist, near, enabled = floats
    expected = (
        hit
        + 1
        + stage * 4
        + skip * 16
        + (early + 1) * 128
        + (adaptive + 1) * 512
        + (stance > 0) * 2048
        + (waist > 0) * 4096
        + near * enabled * 8192
    )
    require(
        np.array_equal(tick, x[:, 6]) and np.array_equal(expected, x[:, 5]),
        "Reach mask disagrees with frozen log",
    )
    return x


def analyze(temp, manifest):
    episodes = manifest["episodes"]
    results = [trace(temp, r) for r in episodes]
    x = np.concatenate(results)
    flags = masks(x)
    host = manifest["host"]
    for name in ("voluntary", "involuntary"):
        host[name + "_switches"] = sum(r[name] for r in episodes)
    report = dict(
        host=host,
        cmake_sha256=manifest["cmake_sha256"],
        episodes=episodes,
        events_sha256=hashlib.sha256(x[:, 4:7].tobytes()).hexdigest(),
        unique_ticks={k: int(m.sum()) for k, m in flags.items()},
        pooled={k: timing(x[m]) for k, m in flags.items()},
        by_order={
            key: {
                k: timing(x[flags[k]], i)
                for k in ("all", "both_accepted", "reach_accepted")
            }
            for i, key in enumerate(("tide_first", "reach_first"))
        },
        by_group={
            key: timing(
                np.concatenate(
                    [
                        a
                        for r, a in zip(episodes, results, strict=True)
                        if r["group"] == key
                    ]
                )
            )
            for key in GROUPS
        },
        clock_ns=base.stats(x[:, 7]),
    )
    return report


def bundle(runs):
    require(len(runs) > 0, "No timing trials")
    for r in runs[1:]:
        for key in ("cmake_sha256", "events_sha256", "unique_ticks"):
            require(r[key] == runs[0][key], "Replay mismatch on " + key)
        for a, b in zip(r["episodes"], runs[0]["episodes"], strict=True):
            require(
                all(
                    a[k] == b[k] for k in ("actor", "case", "group", "ticks", "sha256")
                ),
                "Trajectory divergence",
            )
    src = ev.read(ev.ROOT / "matrix.json")["protocol"]["sources"]
    for path in (Path("tools/reach_bench.py"), Path("tools/span_bench.py")):
        src[path.as_posix()] = sha(path)
    return dict(
        sources=src,
        probe_sha256=hashlib.sha256(WRAPPER.encode("ascii")).hexdigest(),
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        summary_sha256=sha(ev.ROOT / "summary.json"),
        budget_ns=base.BUDGET_NS,
        order=["tide", "reach", "reach", "tide"],
        trials=runs,
        scope="Pinned non-isolated Linux CPU. On each physical Reach replay tick, four independent controller instances consume identical inputs. Only the first Reach command drives the simulated plant. Tide is evaluated in shadow using the Reach wrapper, including the early observer. All five Reach trace hashes must match the frozen matrix.",
        measured="Complete reach::Control::step, from an existing low-level policy target through the observers, branch-specific prediction, planning, drive and torque projection. Includes support and waist handling in Reach. Excludes upstream policy, packet preparation, transport, physics, duplicate checks and logging. No end-to-end or hard deadline guarantee.",
        interpretation="Two samples per arm per tick. Includes episode starts and unadjusted steady-clock overhead. Quantiles use nearest observations. Signed paired changes use Reach minus Tide in each adjacent pair. Accepted means a chosen hit, stage one and no rejection. Shared scheduling load may dominate tails. Repeated runs on the same scenarios do not increase the unique observation count.",
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for r in data["trials"]:
        print(r["host"])
        print(r["unique_ticks"])
        for key in ("all", "both_accepted", "reach_accepted"):
            print(key, r["pooled"][key])


def run(out):
    runs = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="g1-reach-bench-") as directory:
            temp = Path(directory)
            runs.append(analyze(temp, collect(temp)))
    save(bundle(runs), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    run(parser.parse_args().out)
