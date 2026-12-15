"""Time Span planner, drive and Horizon on authenticated, historical control packets.

Linux/WSL microbenchmark only. No model changes and no new closed-loop data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import numpy as np

from tools import arc_fit as fit
from tools import arc_bench as previous
from tools import arc_inverse as inv
from tools.cadence_fit import need, checked, digest

REPORT = Path("review/g1-span/bench.json")
FLAGS = (
    "-O3",
    "-DNDEBUG",
    "-std=c++20",
    "-ffp-contract=off",
    "-Wall",
    "-Wextra",
    "-Werror",
)
NAMES = ("clock", "fixed", "adaptive", "planner_drive", "adaptive_chain", "chain")
REPEATS = 3
BUDGET_NS = 2_000_000
SOURCE = r"""
#include "horizon.hpp"
#include "planner.hpp"
#include "drive.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
#include <sys/resource.h>
#include <sched.h>
#include <stdexcept>
#include <array>
#include <cstdint>
#include <ctime>

namespace {
using Clock=std::chrono::steady_clock;
using Signals=foresight::Signals;
using Config=supermimic::G1RealtimeController::Config;
using Row=std::array<std::uint64_t,11>;
static_assert(Clock::is_steady && sizeof(Signals)==116*4 && sizeof(Row)==88);

struct Stream {
    float transport{};
    std::vector<Signals> inputs;
};

template<class T> void read(T* values,std::size_t n) {
    if(std::fread(values,sizeof(T),n,stdin)!=n) throw std::runtime_error("Bad input");
}
template<class T> inline void consume(const T& v) {
    // Prevent dead-code elimination and motion across clock boundaries.
    asm volatile("" : : "m"(v) : "memory");
}
std::uint64_t ns(Clock::time_point t0,Clock::time_point t1) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();
}
bool authorized(const Signals& x,int phase,float a,int& near) {
    if(near) --near;
    if(!phase && x[109]<x[110] && x[109]<.40f && x[110]>-.34f) near=120;
    return near && x[112]==1 && x[41]<-.64f && x[42]>.34f && x[42]<1.18f &&
           x[111]>=0 && x[111]<=20 && x[115]>=0 && x[115]+a<60;
}

void benchmark(const Config& cfg,const std::vector<Stream>& episodes,std::vector<Row>& rows) {
    std::size_t index=0;
    for (const auto& ep:episodes) {
        arc::Horizon adaptive,fixed;
        span::Planner planner;
        span::Drive drive;
        int near=0,phase=0;
        for(const auto& x:ep.inputs) {
            auto& row=rows[index++];
            const auto a=ep.transport;
            const bool permit=authorized(x,phase,a,near);
            const bool sample=phase==0;
            phase=(phase+1)%10;
            span::Info info{};
            consume(x);
            const auto tc=Clock::now();
            const auto tf=Clock::now();
            const auto f=fixed.step(x,a,false);
            consume(f);
            const auto th=Clock::now();
            const auto h=adaptive.step(x,a,true);
            consume(h);
            const auto start=Clock::now();
            const auto s=planner.step(x,h.hit,h.eta_ms,a,permit,sample,true,info);
            consume(s);
            consume(info);
            const auto tau=drive.step(x,cfg,a,s.q,s.dq,s.ddq,permit && s.stage);
            consume(tau);
            const auto end=Clock::now();
            row[0]=ns(tc,tf);
            row[1]=ns(tf,th);
            row[2]=ns(th,start);
            row[3]=ns(start,end);
            row[4]=ns(th,end);
            row[5]=ns(tf,end);
            row[6]=permit;
            row[7]=s.stage;
            row[8]=h.hit+1;
            row[9]=f.hit+1;
            row[10]=s.rejected;
            if (s.rejected==5 && (!info.locked || h.hit<0 || s.stage))
                throw std::runtime_error("Unexpected refusal");
        }
    }
    if(index!=rows.size()) throw std::runtime_error("Wrong benchmark length");
}
}

int main(int argc,char** argv) {
    if(argc!=3) return 1;
    const int cpu=std::stoi(argv[1]),reps=std::stoi(argv[2]);
    if(cpu<0 || cpu>=CPU_SETSIZE) return 2;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu,&mask);
    if(sched_setaffinity(0,sizeof(mask),&mask)!=0 || sched_getcpu()!=cpu) return 3;
    Config cfg{};
    for (auto& joint:{&cfg.kp,&cfg.kd,&cfg.torque_limit}) read(joint->data(),29);
    std::uint32_t n;
    read(&n,1);
    std::vector<Stream> streams(n);
    std::size_t length=0;
    for(auto& ep:streams) {
        std::uint32_t ticks;
        read(&ticks,1);
        read(&ep.transport,1);
        ep.inputs.resize(ticks);
        read(ep.inputs.data(),ticks);
        length+=ticks;
    }
    std::vector<Row> rows(length);
    // A full warm-up establishes the immutable alarm and motion masks.
    for(int rep=-1;rep<reps;++rep) {
        if(sched_getcpu()!=cpu) return 4;
        rusage start{},stop{};
        getrusage(RUSAGE_THREAD,&start);
        const auto cpu_start=std::clock();
        const auto wall_start=Clock::now();
        benchmark(cfg,streams,rows);
        const auto elapsed=ns(wall_start,Clock::now());
        const auto used=std::clock()-cpu_start;
        getrusage(RUSAGE_THREAD,&stop);
        if(sched_getcpu()!=cpu) return 5;
        std::fprintf(stderr,"%d %.6f %.6f %ld %ld\n",rep,elapsed*1e-9,double(used)/CLOCKS_PER_SEC,
                     stop.ru_nivcsw-start.ru_nivcsw,stop.ru_nvcsw-start.ru_nvcsw);
        if(rep>=0 && std::fwrite(rows.data(),sizeof(Row),rows.size(),stdout)!=rows.size()) return 6;
    }
}
"""


def observations(path, fit_data):
    doc = json.loads(checked(fit.prev.CAPTURE / "index.json", fit.INDEX))
    index = {(r["actor"], r["case"]): r for r in fit_data["episodes"]}
    masks = []
    expected = []
    need(len(index) == len(doc["episodes"]) == 246, "Wrong benchmark sample")
    with path.open("wb") as f:
        f.write(previous.config().tobytes())
        f.write(struct.pack("<I", 82))
        for s in doc["episodes"]:
            if s["actor"] not in ("relay_s1", "relay_s2"):
                continue
            ref = index.pop((s["actor"], s["case"]))
            n = ref["ticks"]
            delay = ref["actuator_ms"]
            x = checked(fit.prev.CAPTURE / s["features"], ref["features_sha256"])
            masks.append(
                fit.permission(np.frombuffer(x, dtype="<f4").reshape(n, 116), delay)
            )
            expected.append((n, ref["adaptive"]["alarms"], ref["fixed"]["alarms"]))
            f.write(struct.pack("<If", n, delay))
            f.write(x)
    need(len(masks) == 82, "Wrong Relay sample")
    return np.concatenate(masks), expected


def stats(v):
    need(len(v) > 0 and np.all(v >= 0), "Empty or invalid timing window")
    med, p95, p99 = np.percentile(v, [50, 95, 99], method="nearest")
    return dict(
        n=len(v),
        p50_ns=int(med),
        median_ns=int(med),
        p95_ns=int(p95),
        p99_ns=int(p99),
        max_ns=int(v.max()),
        over_2ms=int((v > BUDGET_NS).sum()),
        at_least_2ms=int((v >= BUDGET_NS).sum()),
    )


def summarize(data, permit, expected):
    need(
        np.array_equal(data[0, :, 6], permit)
        and np.all(data[:, :, 6:] == data[:1, :, 6:]),
        "Eligibility or pulse drift",
    )
    begin = 0
    for n, ada, fixed in expected:
        episode = data[0, begin : begin + n]
        need(
            (episode[:, 8] > 0).sum() == ada and (episode[:, 9] > 0).sum() == fixed,
            "Forecast trace changed",
        )
        begin += n
    need(
        begin == len(permit) and np.all((data[0, :, 7] > 0) <= permit),
        "Motion eligibility mismatch",
    )
    stage = data[0, :, 7]
    pulse = data[0, :, 8] > 0
    rejected = data[0, :, 10]
    need(
        np.all(np.isin(rejected, np.arange(6)))
        and np.all(np.isin(stage, np.arange(4)))
        and not np.any((rejected > 0) & ~pulse)
        and not np.any(pulse & ~permit)
        and np.all(stage[pulse & (rejected == 0)] == 1)
        and not np.any(stage[rejected == 5]),
        "Unexpected trigger disposition",
    )
    masks = dict(
        all=np.ones(len(permit), bool),
        plan=pulse & (rejected == 0),
        blocked=rejected == 5,
        other_refused=(rejected > 0) & (rejected != 5),
        ordinary=~pulse,
        motion=(stage > 0) & ~pulse,
        idle=(stage == 0) & ~pulse,
    )

    def describe(d):
        return {
            k: {name: stats(d[:, mask, i].reshape(-1)) for i, name in enumerate(NAMES)}
            for k, mask in masks.items()
        }

    return dict(
        refusals={str(i): int((rejected == i).sum()) for i in range(1, 6)},
        unique_ticks={k: int(v.sum()) for k, v in masks.items()},
        pooled=describe(data),
        rounds=[describe(data[i : i + 1]) for i in range(len(data))],
    )


def snapshot(cpu):
    lines = Path("/proc/stat").read_text().splitlines()

    def parse(label):
        vals = [
            int(i)
            for i in next(s for s in lines if s.startswith(label + " ")).split()[1:9]
        ]
        return [sum(vals), vals[3] + vals[4]]

    return dict(
        all=parse("cpu"),
        pin=parse(f"cpu{cpu}"),
        load_1m=float(Path("/proc/loadavg").read_text().split()[0]),
    )


def run(out=REPORT):
    fit_data = json.loads(fit.REPORT.read_bytes())
    need(
        fit_data["header_sha256"] == digest(fit.RT / "horizon.hpp")
        and fit_data["weights_sha256"] == digest(fit.RT / "horizon_weights.hpp"),
        "Changed forecaster",
    )
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[-1]
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    with tempfile.TemporaryDirectory(prefix="span-bench-") as td:
        temp = Path(td)
        source = temp / "bench.cpp"
        binary = temp / "bench"
        source.write_text(SOURCE, encoding="ascii")
        subprocess.run(
            [
                "g++",
                *FLAGS,
                "-Itools/span_rt",
                "-Itools/arc_rt",
                "-Icpp_deploy/include",
                source,
                "-o",
                binary,
            ],
            check=True,
        )
        inp = temp / "packets.bin"
        permit, expected = observations(inp, fit_data)
        need(len(permit) == sum(x[0] for x in expected), "Tick mismatch")
        print(
            "Warm-up and three rounds on logical CPU",
            cpu,
            "samples",
            len(permit),
            flush=True,
        )
        result = temp / "times.bin"
        with inp.open("rb") as fin, result.open("wb") as fout:
            before = snapshot(cpu)
            start = time.monotonic()
            process = subprocess.run(
                [binary, str(cpu), str(REPEATS)],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=600,
            )
            wall = time.monotonic() - start
            after = snapshot(cpu)
        rounds = []
        for s in process.stderr.splitlines():
            i, duration, used, invol, vol = s.split()
            rounds.append(
                dict(
                    round=int(i),
                    elapsed_s=float(duration),
                    cpu_s=float(used),
                    involuntary_switches=int(invol),
                    voluntary_switches=int(vol),
                )
            )
        need(
            [r["round"] for r in rounds] == list(range(-1, REPEATS)),
            "Timing trace incomplete",
        )
        busy = {
            name: 1
            - (after[name][1] - before[name][1]) / (after[name][0] - before[name][0])
            for name in ("all", "pin")
        }
        timings = np.memmap(result, dtype="<u8", mode="r").reshape(
            REPEATS, len(permit), 11
        )
        report = summarize(timings, permit, expected)
        del timings
    report.update(
        source_sha256=digest(Path(__file__)),
        probe_sha256=hashlib.sha256(SOURCE.encode("ascii")).hexdigest(),
        capture_sha256=fit.INDEX,
        fit_sha256=digest(fit.REPORT),
        meta_sha256=inv.META_SHA,
        scene_sha256=inv.SCENE_SHA,
        arc_bench_sha256=digest(Path(previous.__file__)),
        headers={
            p.as_posix(): digest(p)
            for p in (
                *sorted(fit.RT.glob("*.hpp")),
                Path("tools/span_rt/planner.hpp"),
                Path("tools/span_rt/drive.hpp"),
                Path("tools/foresight_rt/signals.hpp"),
                Path("cpp_deploy/include/g1_realtime_controller.hpp"),
            )
        },
        host=dict(
            cpu_model=model,
            logical_cpus=len(allowed),
            pinned_cpu=cpu,
            wsl="microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower(),
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
            flags=FLAGS,
            cpu_busy_fraction=busy,
            load_1m_before=before["load_1m"],
            load_1m_after=after["load_1m"],
            elapsed_s=wall,
            rounds=rounds,
        ),
        episodes=len(expected),
        repeats=REPEATS,
        warmup=1,
        budget_ns=BUDGET_NS,
        scope="WSL/Linux steady-clock microbenchmark on 82 historical Relay episodes from Cadence, both seeds and all 41 routes and link combinations. "
        "Authenticated observations and independent checks for permission and both Horizon alarm counts. Replay the trajectory without feeding commands into the plant. "
        "Resident inputs on one pinned logical CPU. One complete warm-up then three measured replays. Nanoseconds, nearest sample quantiles, unadjusted clock overhead. "
        "Pooled counts include repeats. Unique ticks are counted once. Warm-up is round -1. Shared host CPU activity includes the benchmark, other jobs and VM scheduling. "
        "Load averages, CPU share and context switches describe observed host conditions only. No hard real-time guarantee or device measurement.",
        measured="Each tick times fixed Horizon, adaptive Horizon and planner plus Drive consecutively. Adaptive_chain starts at adaptive Horizon. "
        "Chain also includes the fixed observer, as used by Span. Nested intervals include intervening timestamps. All outputs consumed with compiler barriers. "
        "Plan means an accepted trigger, blocked means same-lip refusal (skip 5), other_refused includes busy and invalid plans. Ordinary ticks have no pulse and include active motions and idle ticks. "
        "No sensor filtering, policy inference, pre-Horizon observers, packet assembly, final projection, transport, simulation, logging, scheduler or I/O in the timed calls.",
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(report["unique_ticks"], report["host"])
    for key in ("all", "plan", "blocked", "ordinary"):
        print(key, report["pooled"][key]["chain"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORT)
    run(p.parse_args().out)
