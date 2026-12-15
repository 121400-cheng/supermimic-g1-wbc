"""Tide versus frozen Span on matched historical Relay observations. Linux/WSL only."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np

from tools import span_bench as span
from tools.span_bench import fit, inv, FLAGS, BUDGET_NS, digest, need

REPORT = Path("review/g1-tide/bench.json")
ARMS = ("span", "tide")
ORDER = ("span", "tide", "tide", "span")
NAMES = ("clock", "horizons", "vertical", "planner", "drive", "post_horizons", "chain")

# Reuse only the packet reader, pinned driver, permission guard and timer
# barriers from Span. The two independent controllers see identical packets.
BENCH = r"""
template<bool New>
struct Path {
    arc::Horizon adaptive,fixed;
    std::conditional_t<New,tide::Planner,span::Planner> planner;
    std::conditional_t<New,tide::Drive,span::Drive> drive;
    tide::Vertical z;
    void tick(const Signals& x,float bus,bool permit,bool sample,const Config& cfg,Row& row){
        constexpr int k=New?12:0;
        span::Info info{};
        tide::Trace trace{};
        consume(x);
        const auto t0=Clock::now();
        const auto t1=Clock::now();
        const auto f=fixed.step(x,bus,false);
        consume(f);
        const auto h=adaptive.step(x,bus,true);
        consume(h);
        const auto t2=Clock::now();
        if constexpr(New) {
            z.update(x);
            consume(z);
            if(h.hit>=0){
                const double dt=.001*h.eta_ms;
                trace.dz=1000.*z.predict(dt);
                trace.old_dz=1000.*span::future::predict(x,dt)[12];
                consume(trace);
            }
        }
        const auto t3=New?Clock::now():t2;
        arc::Motion motion{};
        if constexpr(New){
            motion=planner.step(x,h.hit,h.eta_ms,bus,permit,sample,info,trace,z,true,true);
            consume(trace);
        } else {
            motion=planner.step(x,h.hit,h.eta_ms,bus,permit,sample,true,info);
        }
        consume(motion);
        consume(info);
        const auto t4=Clock::now();
        const auto tau=drive.step(x,cfg,bus,motion.q,motion.dq,motion.ddq,permit && motion.stage);
        consume(tau);
        const auto t5=Clock::now();
        row[k+0]=ns(t0,t1); row[k+1]=ns(t1,t2); row[k+2]=ns(t2,t3);
        row[k+3]=ns(t3,t4); row[k+4]=ns(t4,t5); row[k+5]=ns(t2,t5);
        row[k+6]=ns(t1,t5); row[k+7]=permit; row[k+8]=h.hit+1;
        row[k+9]=f.hit+1; row[k+10]=motion.stage; row[k+11]=motion.rejected;
    }
};
void benchmark(const Config& cfg,const std::vector<Stream>& episodes,std::vector<Row>& rows,
               bool tide_first){
    std::size_t index=0;
    for(const auto& ep:episodes){
        Path<false> old;
        Path<true> fresh;
        int near=0,phase=0;
        for(const auto& x:ep.inputs){
            auto& row=rows[index++];
            const auto a=ep.transport;
            const bool permit=authorized(x,phase,a,near);
            const bool sample=phase==0;
            phase=(phase+1)%10;
            if(tide_first){
                fresh.tick(x,a,permit,sample,cfg,row);
                old.tick(x,a,permit,sample,cfg,row);
            } else {
                old.tick(x,a,permit,sample,cfg,row);
                fresh.tick(x,a,permit,sample,cfg,row);
            }
        }
    }
    if(index!=rows.size())throw std::runtime_error("Packet count mismatch");
}
}
"""
SOURCE = (
    span.SOURCE.split("void benchmark(")[0]
    .replace(
        '#include "drive.hpp"',
        '#include "span_rt/drive.hpp"\n#include "tide_rt/sweep.hpp"\n#include "tide_rt/drive.hpp"\n#include <type_traits>',
    )
    .replace("uint64_t,11", "uint64_t,24")
    .replace("sizeof(Row)==88", "sizeof(Row)==192")
    + BENCH
    + "\nint main("
    + span.SOURCE.split("int main(")[1].replace(
        "benchmark(cfg,streams,rows);", "benchmark(cfg,streams,rows,rep==1 || rep==2);"
    )
)


def classify(data, permit, expected):
    need(data.shape == (len(ORDER), len(permit), 2, 12), "Unexpected trace shape")
    observed = data[:, :, :, 7:]
    need(np.all(observed == observed[0]), "Nonrepeatable masks")
    need(
        np.all(observed[0, :, 0, :3] == observed[0, :, 1, :3])
        and np.array_equal(observed[0, :, 0, 0], permit),
        "Mismatched packets or permission",
    )
    need(
        not data[:, :, 0, 2].any()
        and np.array_equal(data[:, :, :, 5], data[:, :, :, 2:5].sum(-1))
        and np.array_equal(data[:, :, :, 6], data[:, :, :, 1] + data[:, :, :, 5]),
        "Invalid clock intervals",
    )
    pulse = observed[0, :, 0, 1] > 0
    fixed = observed[0, :, 0, 2] > 0
    index = 0
    for ticks, adaptive_count, fixed_count in expected:
        s = slice(index, index + ticks)
        need(
            pulse[s].sum() == adaptive_count and fixed[s].sum() == fixed_count,
            "Changed alerts",
        )
        index += ticks
    need(index == len(permit) and not np.any(pulse & ~permit), "Invalid alert count")
    stage = observed[0, :, :, 3]
    reject = observed[0, :, :, 4]
    accepted = pulse[:, None] & (reject == 0)
    need(
        np.all(np.isin(stage, np.arange(4)))
        and np.all(np.isin(reject, np.arange(6)))
        and not np.any((reject > 0) & ~pulse[:, None])
        and not np.any((stage > 0) & ~permit[:, None])
        and np.all(stage[accepted] == 1)
        and not np.any(stage[reject == 5]),
        "Invalid plan state",
    )
    return dict(
        all=np.ones(len(permit), bool),
        ordinary=~pulse,
        alarm=pulse,
        both_accepted=accepted.all(axis=1),
        only_span=accepted[:, 0] & ~accepted[:, 1],
        only_tide=accepted[:, 1] & ~accepted[:, 0],
        neither=pulse & ~accepted.any(axis=1),
        both_moving=(stage > 0).all(axis=1) & ~pulse,
        both_idle=(stage == 0).all(axis=1) & ~pulse,
    )


def summarize(data, permit, expected):
    masks = classify(data, permit, expected)

    def describe(v):
        stats = {
            name: {
                field: span.stats(v[:, :, i, k].reshape(-1))
                for k, field in enumerate(NAMES)
            }
            for i, name in enumerate(ARMS)
        }
        delta = v[:, :, 1, 6].astype(np.int64) - v[:, :, 0, 6].astype(np.int64)
        q = np.percentile(delta, [50, 95, 99], method="nearest")
        stats["paired_change_ns"] = dict(
            p50=int(q[0]),
            p95=int(q[1]),
            p99=int(q[2]),
            tide_slower=int((delta > 0).sum()),
            tide_faster=int((delta < 0).sum()),
        )
        return stats

    used = {k: v for k, v in masks.items() if v.any()}
    return dict(
        unique_ticks={k: int(v.sum()) for k, v in masks.items()},
        disposition_sha256=hashlib.sha256(data[0, :, :, 7:].tobytes()).hexdigest(),
        pooled={k: describe(data[:, mask]) for k, mask in used.items()},
        by_round=[
            {
                k: describe(v[None, mask])
                for k, mask in used.items()
                if k in ("all", "both_accepted")
            }
            for v in data
        ],
    )


def run(out=REPORT):
    fit_data = json.loads(fit.REPORT.read_bytes())
    need(
        fit_data["header_sha256"] == digest(fit.RT / "horizon.hpp")
        and fit_data["weights_sha256"] == digest(fit.RT / "horizon_weights.hpp"),
        "Changed Horizon",
    )
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[-1]
    with tempfile.TemporaryDirectory(prefix="tide-bench-") as td:
        tmp = Path(td)
        src = tmp / "probe.cpp"
        exe = tmp / "probe"
        src.write_text(SOURCE, encoding="ascii")
        subprocess.run(
            [
                "g++",
                *FLAGS,
                "-Itools",
                "-Itools/span_rt",
                "-Itools/arc_rt",
                "-Icpp_deploy/include",
                src,
                "-o",
                exe,
            ],
            check=True,
        )
        inp = tmp / "packets.bin"
        permit, expected = span.observations(inp, fit_data)
        print("Observations", len(permit), "pinned CPU", cpu, flush=True)
        result = tmp / "latency.bin"
        with inp.open("rb") as fin, result.open("wb") as fout:
            before = span.snapshot(cpu)
            start = time.monotonic()
            p = subprocess.run(
                [exe, str(cpu), str(len(ORDER))],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=600,
            )
            elapsed = time.monotonic() - start
            after = span.snapshot(cpu)
        rounds = []
        for line in p.stderr.splitlines():
            i, t, used, invol, vol = line.split()
            rounds.append(
                dict(
                    round=int(i),
                    elapsed_s=float(t),
                    cpu_s=float(used),
                    involuntary_switches=int(invol),
                    voluntary_switches=int(vol),
                )
            )
        need(
            [r["round"] for r in rounds] == list(range(-1, len(ORDER))),
            "Incomplete trace",
        )
        busy = {
            k: 1 - (after[k][1] - before[k][1]) / (after[k][0] - before[k][0])
            for k in ("all", "pin")
        }
        table = np.memmap(result, dtype="<u8", mode="r").reshape(
            len(ORDER), len(permit), 2, 12
        )
        doc = summarize(table, permit, expected)
        del table
    source = (
        Path("tools/tide_bench.py"),
        Path(span.__file__).relative_to(Path.cwd()),
        Path(span.previous.__file__).relative_to(Path.cwd()),
        Path("tools/foresight_rt/signals.hpp"),
        Path("cpp_deploy/include/g1_realtime_controller.hpp"),
        Path("tools/span_rt/planner.hpp"),
        Path("tools/span_rt/drive.hpp"),
        *sorted(Path("tools/arc_rt").glob("*.hpp")),
        *sorted(Path("tools/span_future").glob("*.hpp")),
        *sorted(Path("tools/tide_rt").glob("*.hpp")),
    )
    doc.update(
        sources={p.as_posix(): digest(p) for p in source},
        probe_sha256=hashlib.sha256(SOURCE.encode("ascii")).hexdigest(),
        capture_sha256=fit.INDEX,
        fit_sha256=digest(fit.REPORT),
        meta_sha256=inv.META_SHA,
        scene_sha256=inv.SCENE_SHA,
        episodes=len(expected),
        budget_ns=BUDGET_NS,
        first_arm=list(ORDER),
        warmups=1,
        host=dict(
            cpu_model=next(
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            logical_cpus=len(allowed),
            pinned_cpu=cpu,
            wsl="microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower(),
            load_1m_before=before["load_1m"],
            load_1m_after=after["load_1m"],
            cpu_busy_fraction=busy,
            elapsed_s=elapsed,
            rounds=rounds,
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
            flags=FLAGS,
        ),
        scope="Matched WSL/Linux microbenchmark on 82 archived Relay episodes, no plant feedback. Both paths have independent controller state per episode. One warm-up and four measured replays on a shared pinned logical CPU. Span first on rounds 0 and 3, Tide first on 1 and 2. No isolated core, deadline guarantee or hardware measurement.",
        measured="Span uses original fixed and adaptive Horizon, Span planner with locking and Span drive. Tide uses both Horizon observers, vertical neural update every tick, on-alert vertical and historical predictor diagnostics, swept planner with dynamic height and floor enabled, and Tide drive. Span excludes the extra vertical shadow observer in the later Tide wrapper. Planner and drive outputs are consumed. Excludes the policy, sensor processing, permission tests, packet packing, final torque projection, transport, simulation and logging.",
        interpretation="Nanosecond steady-clock intervals with unadjusted timestamp overhead. Chain sums both horizons, vertical update if present, planner and drive. Pooled timing counts include all four passes. Unique counts do not. Quantiles use nearest samples. Paired changes use Tide minus Span on identical ticks. Compare both_accepted to avoid conditioning on different plans. Shared WSL load and preemption affect the tails.",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(doc["unique_ticks"], doc["host"])
    for key in ("all", "both_accepted"):
        print(key, [doc["pooled"][key][a]["chain"] for a in ARMS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    run(parser.parse_args().out)
