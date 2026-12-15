"""Bridge receiver calibration and transfer on the frozen Pulse incremental servo rig."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tools import pulse_drive as p
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/bridge_drive/candidate.hpp"
REPORT = ROOT / "review/g1-bridge/drive.json"
START = [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0]


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="bridge-drive-") as tmp:
        d = Path(tmp)
        h = HEADER.read_text().replace("../pulse_rt/", "pulse_rt/")
        if tune:
            h = h.replace("namespace bridge {", "namespace bridge_fit {").replace(
                "inline constexpr double gain[]", "inline double gain[]"
            )
        (d / "candidate.hpp").write_text(h)
        src = p.inject()
        check(src.count("pulse::Receiver rx_peer;") == 1, "Changed fixture")
        src = src.replace(
            "pulse::Receiver rx_peer;",
            ("bridge_fit" if tune else "bridge") + "::Receiver rx_peer;",
        )
        old = "pos[j]=float(origin+a[k][i]);speed[j]=float(vel[k][i]);"
        check(src.count(old) == 1, "Unexpected observation path")
        # Delay only the measurement. The installed reference and scoring
        # clock still follow the actual packet, with the post-step state.
        src = src.replace(
            old,
            "const int at=std::max(0,int(k)-observe_ticks);pos[j]=float(origin+a[at][i]);speed[j]=float(vel[at][i]);",
        )
        source = d / "run.cpp"
        source.write_text(
            '#include "candidate.hpp"\n#include "accord_rt/link.hpp"\n#include "pact_rt/link.hpp"\n#include "strata_rt/receiver.hpp"\n#include "tempo_rt/drive.hpp"\n#include "landing_rt/inverse.hpp"\n'
            + 'static int observe_ticks=0;\nextern "C" void latency(int n){observe_ticks=std::clamp(n,0,8);}\n'
            + src
            + (
                '\nextern "C" void set(const double* a){std::copy_n(a,12,bridge_fit::detail::gain);}\n'
                if tune
                else ""
            )
        )
        lib = d / "drive.so"
        subprocess.run(
            [
                "g++",
                *p.reach.FLAGS,
                "-I",
                ROOT / "tools",
                "-I",
                ROOT / "cpp_deploy/include",
                source,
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
        if tune:
            dll.set.argtypes = [
                np.ctypeslib.ndpointer(np.float64, shape=(12,), flags="C_CONTIGUOUS")
            ]
            dll.set.restype = None
        yield dll


def fit():
    jobs, payload = p.development()
    cuts = np.cumsum([0] + [len(j[3]) for j in jobs])
    desired = np.vstack([r[3][p.tide.span.received(r[4]), :, 0] for r in jobs])
    idx = np.concatenate(
        [i + p.tide.span.received(r[4]) for i, r in zip(cuts[:-1], jobs, strict=True)]
    )
    starts = np.searchsorted(idx, cuts[:-1] + 160)
    ends = np.searchsorted(idx, cuts[1:] - 101)
    masks = np.array([r[0]["profile"] in ("jitter", "mixed", "burst") for r in jobs])
    jitter = np.array([r[0]["profile"] == "jitter" for r in jobs])

    def rms(x, a, b):
        c = np.r_[0.0, np.cumsum(np.mean(x * x, axis=1))]
        return np.sqrt((c[b] - c[a]) / (b - a))

    records = []
    with engine(True) as dll:
        ref = p.run(dll, "background", payload)[:, 0:9:3]

        def run(q):
            dll.set(np.array(q, dtype=float))
            z = p.run(dll, "pulse", payload)
            move = z[:, 0:9:3] - ref
            full = rms(z[:, 20:23] * 1000, starts, ends)
            early = rms(z[:, 20:23] * 1000, starts, starts + 80)
            inc = rms((move - desired) * 1000, starts, ends)
            phase = np.array(
                [
                    abs(p.phase_ms(move[a:b, 1], desired[a:b, 1]))
                    for a, b in zip(cuts[:-1], cuts[1:], strict=True)
                ]
            )
            tau = z[:, 12:15]
            jump = np.abs(np.diff(tau, axis=0, prepend=0))
            peak = np.maximum.reduceat(jump.max(axis=1), cuts[:-1])
            high = np.add.reduceat((jump > 0.950001).sum(axis=1), cuts[:-1])

            def scores(m):
                return np.array(
                    [v[m].mean() for v in [full, early, inc, phase, peak, high]]
                )

            return scores(masks), scores(jitter)

        base, link = run([0.0] * 12)

        def score(q):
            a, b = run(q)
            delta = a - base
            weights = np.array([6.0, 2.0, 1.5, 1.0, 0.70, 0.12])
            loss = float(
                (delta + 0.40 * (b - link) + 3.0 * np.maximum(delta, 0.0)) @ weights
            )
            records.append(dict(q=q, loss=loss, variable=a.tolist(), jitter=b.tolist()))
            return loss

        q = list(START)
        best = score(q)
        grids = [
            (1, [0, 0.05, 0.15, 0.25, 0.5, 0.75, 1.0]),
            (10, [0, 0.05, 0.1, 0.5, 0.7]),
            *[(i, [0, 0.1, 0.25, 0.5, 0.75, 1.0]) for i in [3, 6, 4, 7, 2, 5]],
            (0, [0.3, 0.6, 0.9, 0.96, 0.99]),
            (8, [0, 4, 8, 16]),
            (9, [0.005, 0.01, 0.02, 0.04, 0.08]),
            (11, [0.0, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0]),
        ]
        for k, grid in grids * 2:
            for x in grid:
                trial = q.copy()
                trial[k] = x
                loss = score(trial)
                if loss < best:
                    q = trial
                    best = loss
    print(
        "selected",
        q,
        best,
        base,
        link,
        min(records, key=lambda r: r["loss"]),
        flush=True,
    )
    return dict(
        n=len(jobs),
        variable=base.tolist(),
        jitter=link.tolist(),
        selected=q,
        history=records,
    )


KEYS = (
    "servo_rmse_mrad",
    "servo_first_160_ms_mrad",
    "installed_rmse_mrad",
    "installed_abs_phase_ms",
    "delivered_max_step_nm",
    "above_950_joint_ticks",
    "delivered_cap_joint_ticks",
)
GROUPS = ("jitter", "burst", "mixed", "ramp", "outages")
TAGS = ("profile", "pose", "background", "shape", "rise_ms")


def frozen():
    return [
        float(s)
        for s in HEADER.read_text().split("double gain[]{")[1].split("};")[0].split(",")
    ]


def new_links(original):
    # Two new deterministic link families. Use the old trajectory/load
    # factorial for comparisons so only the delivery schedule changes.
    for tag, cfg, g, motion, _ in original:
        if tag["profile"] != "mixed":
            continue
        for name in ("ramp", "outages"):
            offset = tag["pose"] * 11 + tag["rise_ms"]
            t = np.arange(len(motion)) + offset
            if name == "ramp":
                delay = 4 + np.abs((t // 2) % 16 - 8)
            else:
                delay = np.where(t % 27 < 7, 12, np.where(t % 13 < 3, 9, 4))
            yield dict(tag, profile=name), cfg, g, motion, delay


def compare_case(z, base, tag, ref, delay):
    rx = p.tide.span.received(delay)
    check(np.array_equal(z[:, 11], rx), "Shipment clock")
    start = tag["preload"]
    end = start + (tag["rise_ms"] + 172) // 2
    active = np.where((rx >= start) & (rx < end))[0]
    check(len(active) >= 80, "Incomplete window")
    check(np.array_equal(z[: start + 1], base[: start + 1]), "Background changed")
    original = z[:, 16:19]
    mailed = z[:, 1:9:3]
    installed = z[:, 12:15]
    for y, x in ((mailed, original), (installed, mailed[rx])):
        check(np.all(np.abs(y) <= np.abs(x)) and np.all(y * x >= 0), "Signed envelope")
    diff = np.abs(np.diff(installed, axis=0, prepend=0.0))
    before = np.roll(installed, 1, axis=0)
    check(
        not np.any(
            (diff > 0.950001)
            & (np.abs(installed) > np.abs(before))
            & (installed * before >= 0)
        ),
        "Growth limit",
    )
    check(
        np.max(np.abs(installed) - np.array([4.0, 4.0, 3.0])) <= 1e-6, "Amplitude limit"
    )
    motion = z[:, 0:9:3] - base[:, 0:9:3]
    desired = ref[rx, :, 0]

    def rms(arr):
        return 1000.0 * float(np.sqrt(np.mean(arr**2)))

    return dict(
        zip(
            KEYS,
            [
                rms(z[active, 20:23]),
                rms(z[active[:80], 20:23]),
                rms(motion[active] - desired[active]),
                abs(p.phase_ms(motion[:, 1], desired[:, 1])),
                float(diff.max()),
                int((diff > 0.950001).sum()),
                int((np.abs(installed) >= np.array([4.0, 4.0, 3.0]) - 1e-5).sum()),
            ],
            strict=True,
        )
    )


def tag_of(r):
    return {k: r[k] for k in TAGS}


def evaluate(native, cal, jobs, payload, lag=0, ablate=False):
    q = np.array(frozen(), dtype=float)
    native.latency(lag // 2)
    cal.latency(lag // 2)
    base = p.run(native, "background", payload)
    raw = {"bridge": p.run(native, "pulse", payload)}
    variants = {"pulse": np.zeros_like(q)}
    if ablate:
        variants["no_knee"] = q.copy()
        variants["no_knee"][11] = 0.0
        variants["no_hold"] = q.copy()
        variants["no_hold"][10] = 0.0
        variants["no_servo"] = q.copy()
        variants["no_servo"][2:8] = 0.0
    cal.set(q)
    check(
        np.array_equal(raw["bridge"], p.run(cal, "pulse", payload)),
        "Frozen replay mismatch",
    )
    for arm, value in variants.items():
        cal.set(value)
        raw[arm] = p.run(cal, "pulse", payload)
    rows = []
    a = 0
    for tag, _, _, ref, delay in jobs:
        b = a + len(ref)
        if tag["profile"] not in GROUPS:
            check(
                np.array_equal(raw["pulse"][a:b], raw["bridge"][a:b]),
                "Constant link changed",
            )
        row = tag_of(tag)
        for arm, z in raw.items():
            row[arm] = compare_case(z[a:b], base[a:b], tag, ref, delay)
        rows.append(row)
        a = b
    check(a == len(base), "Case offsets")
    return rows


def summarize(rows):
    results = {}
    for key in ("all", "nonideal", "variable", *p.PROFILES, "ramp", "outages"):
        group = [
            r
            for r in rows
            if key in ("all", r["profile"])
            or (key == "nonideal" and r["profile"] != "ideal")
            or (key == "variable" and r["profile"] in GROUPS)
        ]
        if not group:
            continue
        stat = {"n": len(group)}
        for arm in ("pulse", "bridge", "no_hold", "no_knee", "no_servo"):
            if arm not in group[0]:
                continue
            table = np.array([[r[arm][k] for k in KEYS] for r in group])
            stat[arm] = {
                k: float(v.mean()) if i < 5 else int(v.sum())
                for i, (k, v) in enumerate(zip(KEYS, table.T, strict=True))
            }
            stat[arm]["worst_step_nm"] = float(table[:, 4].max())
        diff = np.array([[r["bridge"][k] - r["pulse"][k] for k in KEYS] for r in group])
        stat["paired"] = {
            k: dict(
                lower=int((v < -1e-8).sum()),
                higher=int((v > 1e-8).sum()),
                worst=float(v.max()),
                case=tag_of(group[int(np.argmax(v))]),
            )
            for k, v in zip(KEYS, diff.T, strict=True)
        }
        xyz = diff[:, [0, 3, 4]]
        stat["all_three_lower"] = int((xyz < -1e-8).all(axis=1).sum())
        stat["all_three_higher"] = int((xyz > 1e-8).all(axis=1).sum())
        stat["all_three_nonincreasing"] = int((xyz <= 1e-8).all(axis=1).sum())
        results[key] = stat
    return results


def verify_reference(rows, prior):
    check(len(rows) == len(prior) == 420, "Missing Pulse cases")
    for r, t in zip(rows, prior, strict=True):
        check(tag_of(r) == tag_of(t), "Case order drift")
        for name in KEYS:
            check(
                abs(r["pulse"][name] - t["pulse"][name]) < 1e-8, "Pulse drift " + name
            )


def study():
    training = fit()
    check(training["selected"] == frozen(), "Production gains differ from calibration")
    original = json.loads(p.REPORT.read_bytes())
    traces, links, src = p.history()
    check(src == original["history"], "Pulse chronology changed")
    geom = p.held_geometry()
    check(
        np.allclose(geom, original["geometry"], atol=1e-9, rtol=0), "G1 geometry drift"
    )
    original_jobs = list(p.heldout(geom, links))
    extra = list(new_links(original_jobs))

    def pack(jobs):
        return p.old.pack(p.tide.previous()["geometry"], jobs, p.SHAPES, traces)

    with engine() as native, engine(True) as cal:
        dev = evaluate(native, cal, *p.development())
        best = min(training["history"], key=lambda r: r["loss"])
        score = summarize(dev)
        for k in ("variable", "jitter"):
            for i, name in enumerate(KEYS[:6]):
                actual = score[k]["bridge"][name]
                check(
                    abs(actual / (score[k]["n"] if i == 5 else 1) - best[k][i]) < 1e-8,
                    "Development drift " + name,
                )
        rows = evaluate(native, cal, original_jobs, pack(original_jobs), ablate=True)
        verify_reference(rows, original["rows"])
        variable = [r for r in original_jobs if r[0]["profile"] in GROUPS]
        replay = variable + extra
        stress = pack(replay)
        cases = {
            "reference": rows,
            "new_links": evaluate(native, cal, extra, pack(extra)),
        }
        for lag in (8, 16):
            cases[f"lag_{lag}ms"] = evaluate(native, cal, replay, stress, lag=lag)
    hashes = [
        Path(__file__),
        HEADER,
        HEADER.with_name("link.hpp"),
        p.HEADER,
        p.REPORT,
        p.accord.REPORT,
        Path(p.__file__),
        Path(p.accord.__file__),
        Path(p.old.__file__),
        Path(p.tide.__file__),
        p.tide.REPORT,
    ]
    return dict(
        schema=1,
        training=training,
        sources={f.relative_to(ROOT).as_posix(): digest(f) for f in hashes},
        history=src,
        rows=cases,
        summary={k: summarize(v) for k, v in cases.items()},
        gain=frozen(),
        default_enabled=False,
        limits="Incremental right-leg fixture only. Additional links reuse motion, load and background. No hardware or whole-body stability inference.",
    )


if __name__ == "__main__":
    study_result = study()
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_bytes(
        (
            json.dumps(study_result, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    )
    for name, s in study_result["summary"].items():
        for k in ("variable", "jitter", "ramp", "outages"):
            if k in s:
                print(name, k, s[k]["n"], s[k]["pulse"], s[k]["bridge"], flush=True)
