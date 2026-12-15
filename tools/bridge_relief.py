"""Isolated experiment. Fade authority only while an old packet is held."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import json
import tempfile
import ctypes
import itertools
import subprocess
import numpy as np

from tools import bridge_drive as d, bridge_drive_events as e, pulse_drive as p
from tools.arc_inverse import check, digest, ROOT

HEADER = ROOT / "tools/bridge_relief/receiver.hpp"
REPORT = ROOT / "review/g1-bridge/drive_relief.json"


@contextmanager
def engine():
    src = p.inject()
    for before, after in [
        ("pulse::Receiver rx_peer;", "relief::Receiver rx_peer{other_rate,knee_rate};"),
        (
            "pos[j]=float(origin+a[k][i]);speed[j]=float(vel[k][i]);",
            "const int at=std::max(0,int(k)-observe_ticks);pos[j]=float(origin+a[at][i]);speed[j]=float(vel[at][i]);",
        ),
    ]:
        check(src.count(before) == 1, "Changed fixture")
        src = src.replace(before, after)
    with tempfile.TemporaryDirectory(prefix="bridge-relief-") as tmp:
        path = Path(tmp)
        cpp = path / "study.cpp"
        cpp.write_text(
            """#include "bridge_relief/receiver.hpp"
#include "accord_rt/link.hpp"
#include "pact_rt/link.hpp"
#include "strata_rt/receiver.hpp"
#include "tempo_rt/drive.hpp"
#include "landing_rt/inverse.hpp"
static int observe_ticks=0;
static double other_rate=0.,knee_rate=0.;
extern "C" void settings(double o,double k,int lag){
    other_rate=o;knee_rate=k;observe_ticks=std::clamp(lag,0,8);
}
"""
            + src
        )
        lib = path / "study.so"
        subprocess.run(
            [
                "g++",
                *p.reach.FLAGS,
                "-I",
                ROOT / "tools",
                "-I",
                ROOT / "cpp_deploy/include",
                cpp,
                "-o",
                lib,
            ],
            check=True,
        )
        dll = ctypes.CDLL(str(lib))
        fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        dll.simulate.argtypes = [ctypes.c_int, ctypes.c_int, fp, fp]
        dll.simulate.restype = ctypes.c_int
        dll.settings.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int]
        dll.settings.restype = None
        yield dll


def run(lib, payload, rate, lag):
    lib.settings(*rate, lag // 2)
    return p.run(lib, "pulse", payload)


def measurements(z, base, jobs):
    cursor = 0
    for tag, _, _, ref, delay in jobs:
        sl = slice(cursor, cursor + len(ref))
        cursor += len(ref)
        yield d.compare_case(z[sl], base[sl], tag, ref, delay), sl
    check(cursor == len(z), "Misaligned jobs")


def score(trial, start):
    f, a, i, ph, peak, n = np.asarray(trial) - start
    return float(
        peak
        + 0.12 * n
        + 1.5 * max(0.0, f)
        + 0.5 * max(0.0, a)
        + 0.4 * max(0.0, i)
        + 0.6 * max(0.0, ph)
    )


def fit(lib):
    all_jobs, _ = p.development()
    jobs = [j for j in all_jobs if j[0]["profile"] in d.GROUPS]
    traces, _, _ = p.accord.history()
    payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.accord.SHAPES, traces)
    base = p.run(lib, "background", payload)
    trials = []
    for rate in itertools.product(
        [0.0, 0.10, 0.20, 0.35, 0.5], [0.0, 0.10, 0.20, 0.35, 0.50, 0.60]
    ):
        z = run(lib, payload, rate, 0)
        table = [
            [vals[k] for k in d.KEYS[:6]] for vals, sl in measurements(z, base, jobs)
        ]
        m = np.mean(table, axis=0).tolist()
        if not trials:
            start = m
        trials.append(dict(rate=list(rate), means=m, loss=score(m, start)))
    rate = min(trials[1:], key=lambda r: r["loss"])["rate"]
    print(
        "Fit", len(jobs), start, rate, min(trials, key=lambda r: r["loss"]), flush=True
    )
    return dict(
        n=len(jobs),
        trials=trials,
        selected=rate,
        best_including_off=min(trials, key=lambda r: r["loss"])["rate"],
    )


def study():
    doc = json.loads(d.REPORT.read_bytes())
    with engine() as lib:
        training = fit(lib)
        traces, links, src = p.history()
        check(src == doc["history"], "History changed")
        geom = json.loads(p.REPORT.read_bytes())["geometry"]
        fixed = list(p.heldout(geom, links))
        jobs = [j for j in fixed if j[0]["profile"] in d.GROUPS] + list(
            d.new_links(fixed)
        )
        payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.SHAPES, traces)
        background = p.run(lib, "background", payload)
        series = {}
        for lag in (0, 8, 16):
            key = f"lag_{lag}ms"
            cases = doc["rows"]
            refs = (
                cases[key]
                if lag
                else [r for r in cases["reference"] if r["profile"] in d.GROUPS]
                + cases["new_links"]
            )
            z = run(lib, payload, (0.0, 0.0), lag)
            candidate = run(lib, payload, training["selected"], lag)
            items = []
            events = []
            for r, job, (a, sl), (b, other) in zip(
                refs,
                jobs,
                measurements(z, background, jobs),
                measurements(candidate, background, jobs),
                strict=True,
            ):
                check(sl == other and d.tag_of(job[0]) == d.tag_of(r), "Pair changed")
                check(
                    all(abs(r["bridge"][k] - a[k]) < 1e-8 for k in d.KEYS),
                    "Baseline changed",
                )
                rx = p.tide.span.received(job[4])
                first = int(
                    np.flatnonzero(
                        (np.diff(rx, prepend=-1) == 0) & (rx >= job[0]["preload"])
                    )[0]
                )
                check(
                    np.array_equal(z[sl][:first], candidate[sl][:first]),
                    "Noncausal output",
                )
                change = e.compare(rx, z[sl], candidate[sl])
                events.append(dict(d.tag_of(r), events=change))
                items.append(dict(d.tag_of(r), frozen=a, relief=b))
            series[key] = dict(
                rows=items, summary=summarize(items), transitions=transitions(events)
            )
            print(
                key,
                series[key]["summary"]["variable"],
                series[key]["transitions"],
                flush=True,
            )
    sources = [
        Path(__file__),
        HEADER,
        d.HEADER,
        d.REPORT,
        Path(d.__file__),
        Path(e.__file__),
    ]
    return dict(
        training=training,
        series=series,
        default_enabled=False,
        sources={f.relative_to(ROOT).as_posix(): digest(f) for f in sources},
        limits="Post hoc on the same holdout. Rates fitted only on Accord. No whole-body evaluation of this adapter.",
    )


def transitions(events):
    out = e.summarize(events)["all"]
    return dict(
        frozen=out["pulse"],
        relief=out["bridge"],
        added=out["added"],
        removed=out["removed"],
    )


def summarize(rows):
    result = {}
    for key in ("variable", *d.GROUPS):
        group = [r for r in rows if key in ("variable", r["profile"])]
        g = {"n": len(group)}
        for arm in ("frozen", "relief"):
            table = np.array([[r[arm][k] for k in d.KEYS] for r in group])
            g[arm] = {
                k: float(v.mean()) if i < 5 else int(v.sum())
                for i, (k, v) in enumerate(zip(d.KEYS, table.T, strict=True))
            }
            g[arm]["worst_step_nm"] = float(table[:, 4].max())
        result[key] = g
    return result


if __name__ == "__main__":
    REPORT.write_bytes(
        (json.dumps(study(), separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
