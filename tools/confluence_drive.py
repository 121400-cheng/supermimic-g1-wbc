"""Causal signed-authority prediction on the incremental servo fixture."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import argparse
import ctypes
import json
import subprocess
import tempfile

import numpy as np

from tools import bridge_drive as d, bridge_drive_events as e, bridge_relief as rel
from tools import pulse_drive as p
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/confluence_drive/link.hpp"
OUT = ROOT / "review/g1-confluence"
REPORT = OUT / "drive.json"
ARMS = ("pulse", "bridge", "relief", "forecast")


def frozen():
    return [
        float(v)
        for v in HEADER.read_text()
        .split("double tuning[]{")[1]
        .split("};")[0]
        .split(",")
    ]


@contextmanager
def engine(mode="forecast"):
    check(mode in (*ARMS, "tune"), "Bad receiver")
    src = p.inject()
    receivers = {
        "pulse": "pulse::Receiver",
        "bridge": "bridge::Receiver",
        "relief": "relief::Receiver",
        "forecast": "confluence::Receiver",
        "tune": "confluence_fit::Receiver",
    }
    peer = receivers[mode] + " rx_peer" + ("{0.,.1}" if mode == "relief" else "") + ";"
    for before, after in [
        ("pulse::Receiver rx_peer;", peer),
        (
            "pos[j]=float(origin+a[k][i]);speed[j]=float(vel[k][i]);",
            "const int at=std::max(0,int(k)-observe_ticks);pos[j]=float(origin+a[at][i]);speed[j]=float(vel[at][i]);",
        ),
    ]:
        check(src.count(before) == 1, "Changed servo rig")
        src = src.replace(before, after)
    with tempfile.TemporaryDirectory(prefix="confluence-drive-") as tmp:
        folder = Path(tmp)
        h = HEADER.read_text().replace("../bridge_drive/", "bridge_drive/")
        if mode == "tune":
            h = h.replace(
                "namespace confluence {", "namespace confluence_fit {"
            ).replace("inline constexpr double tuning[]", "inline double tuning[]")
        (folder / "candidate.hpp").write_text(h)
        cpp = folder / "bench.cpp"
        cpp.write_text(
            """#include "candidate.hpp"
#include "bridge_relief/receiver.hpp"
#include "accord_rt/link.hpp"
#include "pact_rt/link.hpp"
#include "strata_rt/receiver.hpp"
#include "tempo_rt/drive.hpp"
#include "landing_rt/inverse.hpp"
static int observe_ticks=0;
extern "C" void latency(int n){observe_ticks=std::clamp(n,0,8);}
"""
            + src
            + (
                '\nextern "C" void set(const double* a){std::copy_n(a,5,confluence_fit::detail::tuning);}\n'
                if mode == "tune"
                else ""
            )
        )
        lib = folder / "drive.so"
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
        dll.latency.argtypes = [ctypes.c_int]
        dll.latency.restype = None
        if mode == "tune":
            dll.set.argtypes = [
                np.ctypeslib.ndpointer(np.float64, shape=(5,), flags="C_CONTIGUOUS")
            ]
            dll.set.restype = None
        yield dll


def loss(m, start):
    # Descriptive development objective, not a physical safety guarantee.
    full, early, inc, phase, peak, high, extreme = np.asarray(m) - start
    return float(
        peak
        + 0.25 * high
        + 0.5 * extreme
        + 3 * max(0.0, full)
        + max(0.0, early)
        + 0.5 * max(0.0, inc)
        + max(0.0, phase)
    )


def train():
    all_jobs, _ = p.development()
    jobs = [j for j in all_jobs if j[0]["profile"] in d.GROUPS]
    traces, _, _ = p.accord.history()
    payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.accord.SHAPES, traces)
    history = []
    with engine("tune") as lib:
        zero = p.run(lib, "background", payload)
        lib.latency(4)

        def run(parameters):
            lib.set(np.array(parameters, dtype=float))
            data = p.run(lib, "pulse", payload)
            table = [
                [v[k] for k in d.KEYS[:6]]
                for v, sl in rel.measurements(data, zero, jobs)
            ]
            metrics = np.mean(table, axis=0).tolist()
            extreme = (np.abs(np.diff(data[:, 12:15], axis=0)) > 2.000001).sum() / len(
                jobs
            )
            return [*metrics, float(extreme)]

        start = run([0.0, 0.0, 0.0, 0.95, 0.0])

        def score(q):
            result = run(q)
            cost = loss(result, start)
            history.append(dict(parameters=q, means=result, loss=cost))
            return cost

        params = [0.1, 1.0, 0.75, 0.90, 1.0]
        best = score(params)
        ranges = [
            (2, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]),
            (0, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.4, 0.5, 0.6]),
            (1, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]),
            (3, [0.6, 0.75, 0.85, 0.90, 0.94, 0.95]),
            (4, [0.0, 0.4, 0.7, 1.0, 1.3]),
        ]
        for j, grid in ranges * 2:
            for x in grid:
                candidate = params.copy()
                candidate[j] = x
                cost = score(candidate)
                if cost < best:
                    best = cost
                    params = candidate
        print(
            "Reference",
            start,
            "Selected",
            min(history, key=lambda r: r["loss"]),
            flush=True,
        )
    return dict(
        jobs=len(jobs), lag_ms=8, reference=start, history=history, selected=params
    )


# The old campaigns contain neither these rises nor these correlated or
# skewed delay sequences. Background and reference amplitudes are reused.
RISES = (72, 78)
NEW = {
    "correlated": (5, "markov", 1, 1.18, 0.19, 0.0031, 2.8, 5.5),
    "asymmetric": (6, "two_tail", 1, 1.29, 0.26, 0.0035, 3.1, 6.3),
}
LAGS = (0, 8, 16)
STATS = (*d.KEYS, "above_2_joint_ticks")


def new_cases(geom):
    for i in range(2):
        for j, name in enumerate(p.SHAPES):
            for rise in RISES:
                ref = np.pad(p.reference(rise, name), ((160, 0), (0, 0), (0, 0)))
                for k, (profile, cfg) in enumerate(NEW.items()):
                    seed = 953900 + 10000 * k + 1000 * i + 100 * j + rise
                    rng = np.random.default_rng(seed)
                    n = len(ref)
                    if k == 0:
                        # A two-state congestion source. Random switch timing
                        # and within-state jitter both depend only on this seed.
                        busy = False
                        delay = np.empty(n, dtype=int)
                        for t in range(n):
                            if rng.random() < (0.18 if busy else 0.085):
                                busy = not busy
                            delay[t] = (
                                rng.integers(9, 13) if busy else rng.integers(4, 7)
                            )
                    else:
                        delay = rng.choice(
                            [4, 5, 8, 11, 12], n, p=[0.12, 0.08, 0.15, 0.25, 0.40]
                        )
                    for bg in p.BACKGROUNDS:
                        tag = dict(
                            pose=i,
                            shape=name,
                            rise_ms=rise,
                            profile=profile,
                            preload=160,
                            knee_rad=p.POSTURES[i][1],
                            transition_ms=48,
                            background=bg,
                            budget_ms=8,
                            seed=seed,
                        )
                        yield tag, cfg, geom[i], ref, delay


def summarize(rows):
    result = {}
    for key in ("all", *sorted(set(r["profile"] for r in rows))):
        subset = [r for r in rows if key == "all" or r["profile"] == key]
        info = {"n": len(subset)}
        for arm in ARMS:
            z = np.array([[r[arm][k] for k in STATS] for r in subset])
            info[arm] = {
                k: float(v.mean()) if i < 5 else int(v.sum())
                for i, (k, v) in enumerate(zip(STATS, z.T, strict=True))
            }
            info[arm]["worst_step_nm"] = float(z[:, 4].max())
        arms = {}
        for a in ARMS[:-1]:
            delta = np.array(
                [[r["forecast"][k] - r[a][k] for k in STATS] for r in subset]
            )
            arms[a] = {
                k: dict(
                    lower=int((v < -1e-8).sum()),
                    higher=int((v > 1e-8).sum()),
                    worst=float(v.max()),
                    worst_case=d.tag_of(subset[int(np.argmax(v))]),
                )
                for k, v in zip(STATS, delta.T, strict=True)
            }
            arms[a]["all_three_lower"] = int(
                (delta[:, [0, 3, 4]] < -1e-8).all(axis=1).sum()
            )
        info["vs"] = arms
        info["changes"] = e.summarize(subset)["all"]
        # compare() keeps the old 'pulse/bridge' role names; rename on export.
        changes = info["changes"]
        changes["forecast"] = changes.pop("bridge")
        changes["bridge"] = changes.pop("pulse")
        result[key] = info
    return result


def historical_refs(lag, bridge, relief):
    rows = bridge["rows"]
    ref = (
        rows[f"lag_{lag}ms"]
        if lag
        else [r for r in rows["reference"] if r["profile"] in d.GROUPS]
        + rows["new_links"]
    )
    other = relief["series"][f"lag_{lag}ms"]["rows"]
    return [
        dict(a, relief=b["relief"])
        for a, b in zip(ref, other, strict=True)
        if d.tag_of(a) == d.tag_of(b)
    ]


def check_refs(rows, reference, arms):
    check(len(rows) == len(reference), "Unexpected history coverage")
    for row, ref in zip(rows, reference, strict=True):
        check(d.tag_of(row) == d.tag_of(ref), "Pair changed")
        for arm in arms:
            check(
                all(abs(row[arm][k] - ref[arm][k]) < 1e-8 for k in d.KEYS),
                "Historical divergence " + arm,
            )


def exercise(libs, jobs, payload, lag, constant=False):
    raw = {}
    for arm, lib in libs.items():
        lib.latency(lag // 2)
        raw[arm] = p.run(lib, "pulse", payload)
    base = p.run(libs["bridge"], "background", payload)
    cal = libs["tune"]
    check(np.array_equal(raw["forecast"], raw.pop("tune")), "Frozen receiver mismatch")
    if constant:
        for a in ARMS[:-1]:
            check(np.array_equal(raw[a], raw["forecast"]), "Constant timing drift")
    rows = []
    offset = 0
    for tag, _, _, ref, delay in jobs:
        sl = slice(offset, offset + len(ref))
        offset += len(ref)
        row = d.tag_of(tag)
        if "seed" in tag:
            row["seed"] = tag["seed"]
        rx = p.tide.span.received(delay)
        for a, z in raw.items():
            x = z[sl]
            r = d.compare_case(x, base[sl], tag, ref, delay)
            r["above_2_joint_ticks"] = int(
                (np.abs(np.diff(x[:, 12:15], axis=0, prepend=0.0)) > 2.000001).sum()
            )
            row[a] = r
        row["events"] = e.compare(rx, raw["bridge"][sl], raw["forecast"][sl])
        rows.append(row)
    check(offset == len(base), "Incomplete servo rig")
    ablations = {}
    if not constant and lag == 8:
        for component, idx in [
            ("no_minimum", 0),
            ("no_slope", 1),
            ("no_lookahead", 2),
            ("knee_only", 4),
        ]:
            q = frozen()
            q[idx] = 0.0
            cal.set(np.array(q))
            z = p.run(cal, "pulse", payload)
            values = np.array(
                [[v[k] for k in d.KEYS] for v, _ in rel.measurements(z, base, jobs)]
            )
            ablations[component] = {
                k: float(v.mean()) if i < 5 else int(v.sum())
                for i, (k, v) in enumerate(zip(d.KEYS, values.T, strict=True))
            }
        cal.set(np.array(frozen()))
    return dict(rows=rows, summary=summarize(rows), ablations=ablations)


def inputs():
    return [
        Path(__file__),
        HEADER,
        p.HEADER,
        p.REPORT,
        p.accord.REPORT,
        p.tide.REPORT,
        d.HEADER,
        d.HEADER.with_name("link.hpp"),
        d.REPORT,
        rel.HEADER,
        rel.REPORT,
        *(
            Path(m.__file__)
            for m in (p, d, rel, e, p.accord, p.old, p.tide, p.prior, p.pact, p.tempo)
        ),
    ]


def study():
    from contextlib import ExitStack

    sources = {f.relative_to(ROOT).as_posix(): digest(f) for f in inputs()}
    training = train()
    check(training["selected"] == frozen(), "Calibration and frozen candidate diverged")
    parent = json.loads(d.REPORT.read_bytes())
    relief = json.loads(rel.REPORT.read_bytes())
    check(relief["training"]["selected"] == [0.0, 0.1], "Relief reference mismatch")
    traces, links, history = p.history()
    check(history == parent["history"], "History changed")
    geometry = json.loads(p.REPORT.read_bytes())["geometry"]
    old = list(p.heldout(geometry, links))
    constant = [j for j in old if j[0]["profile"] not in d.GROUPS]
    historical = [j for j in old if j[0]["profile"] in d.GROUPS] + list(
        d.new_links(old)
    )
    new = list(new_cases(geometry))
    panels = {}
    with ExitStack() as stack:
        libs = {name: stack.enter_context(engine(name)) for name in (*ARMS, "tune")}
        libs["tune"].set(np.array(frozen()))
        for name, jobs in [
            ("constant", constant),
            ("historical", historical),
            ("new", new),
        ]:
            payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.SHAPES, traces)
            for lag in [0] if name == "constant" else LAGS:
                key = f"{name}_{lag}ms"
                panel = exercise(libs, jobs, payload, lag, name == "constant")
                if name == "constant":
                    ref = [
                        r
                        for r in parent["rows"]["reference"]
                        if r["profile"] not in d.GROUPS
                    ]
                    check_refs(panel["rows"], ref, ("pulse", "bridge"))
                if name == "historical":
                    check_refs(
                        panel["rows"], historical_refs(lag, parent, relief), ARMS[:-1]
                    )
                panels[key] = panel
                print(key, panel["summary"]["all"]["forecast"], flush=True)
    return dict(
        schema=1,
        default_enabled=False,
        training=training,
        history=history,
        sources=sources,
        panels=panels,
        conditions=NEW,
        event_columns=[
            "tick",
            "axis",
            "installed_send_tick",
            "advance",
            "kind",
            "bridge",
            "forecast",
        ],
        event_fields=["cause", "installed_step_nm", "minimum_required_step_nm"],
        scope="Offline incremental servo fixture. New timing and loading combinations reuse postures, reference amplitudes and background traces. No target hardware data.",
    )


def verify(doc):
    check(doc["schema"] == 1 and not doc["default_enabled"], "Scope drift")
    check(
        doc["sources"] == {f.relative_to(ROOT).as_posix(): digest(f) for f in inputs()},
        "Changed input",
    )
    train_data = doc["training"]
    check(training_ok(train_data), "Invalid calibration")
    parent = json.loads(d.REPORT.read_bytes())
    relief = json.loads(rel.REPORT.read_bytes())
    check(doc["history"] == parent["history"], "History changed")
    check(
        {k: tuple(v) for k, v in doc["conditions"].items()} == NEW,
        "New conditions drift",
    )
    geom = json.loads(p.REPORT.read_bytes())["geometry"]
    seeds = [dict(d.tag_of(x), seed=x["seed"]) for x, *_ in new_cases(geom)]
    coverage = {
        "constant_0ms": 240,
        **{
            f"{s}_{lag}ms": n
            for s, n in [("historical", 300), ("new", 120)]
            for lag in LAGS
        },
    }
    panels = doc["panels"]
    check(set(panels) == set(coverage), "Missing panel")
    for name, panel in panels.items():
        rows = panel["rows"]
        check(
            len({tuple(r[k] for k in d.TAGS) for r in rows})
            == len(rows)
            == coverage[name],
            "Invalid pairing",
        )
        check(panel["summary"] == summarize(rows), "Summary mismatch")
        if name.startswith("historical"):
            lag = int(name.split("_")[1][:-2])
            check_refs(rows, historical_refs(lag, parent, relief), ARMS[:-1])
        if name.startswith("constant"):
            check_refs(
                rows,
                [
                    r
                    for r in parent["rows"]["reference"]
                    if r["profile"] not in d.GROUPS
                ],
                ("pulse", "bridge"),
            )
            check(
                all(r[a] == r["forecast"] for r in rows for a in ARMS), "Constant drift"
            )
        if name.startswith("new"):
            check(
                [dict(d.tag_of(r), seed=r["seed"]) for r in rows] == seeds,
                "New seed alignment",
            )
        for row in rows:
            events = row["events"]
            check(
                len(set((v[0], v[1]) for v in events)) == len(events),
                "Duplicate transition",
            )
            for col, arm in [(5, "bridge"), (6, "forecast")]:
                check(
                    sum(v[col] is not None for v in events) == row[arm][d.KEYS[5]],
                    "Unmatched transition",
                )
        for arm in ("bridge", "forecast"):
            n = panel["summary"]["all"]
            check(n[arm][d.KEYS[5]] == n["changes"][arm].get("total", 0), "Event drift")
    return True


def training_ok(h):
    return (
        h["jobs"] == 60
        and h["lag_ms"] == 8
        and h["selected"]
        == frozen()
        == min(h["history"], key=lambda r: r["loss"])["parameters"]
        and all(
            abs(r["loss"] - loss(r["means"], h["reference"])) < 1e-10
            for r in h["history"]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(REPORT.read_bytes()))
    else:
        doc = study()
        verify(doc)
        OUT.mkdir(parents=True, exist_ok=True)
        REPORT.write_bytes(
            (json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n").encode()
        )
    print(REPORT, digest(REPORT))


if __name__ == "__main__":
    main()
