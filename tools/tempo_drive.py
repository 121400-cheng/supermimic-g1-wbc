"""Tempo coupled bounded inverse. Offline development and independent replay."""

from __future__ import annotations
from contextlib import contextmanager
import ctypes
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tools import (
    landing_drive as old,
    tide_drive as tide,
    reach_drive as reach,
    arc_inverse as arc,
)
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/tempo_rt/drive.hpp"
REPORT = ROOT / "review/g1-tempo/drive.json"
CAPTURE, INDEX = old.CAPTURE, old.INDEX
HIST = ROOT / "runs/g1_landing/eval"
HIST_SUMMARY = "5353e4d24f24b8941a0325a78cd324123c1fc10fd3d9ff4b693e385a22977473"
POSTURES = ((-0.31, 0.54, -0.20), (-0.74, 1.12, -0.35))
SHAPES = {
    "small": ((-0.005, 0.009, -0.003), (-0.010, 0.018, -0.007)),
    "reverse": ((-0.014, 0.021, 0.009), (-0.019, 0.027, -0.007)),
    "equal": ((-0.021, 0.033, -0.019), (-0.021, 0.033, -0.019)),
    "high": ((-0.034, 0.053, -0.043), (-0.025, 0.041, -0.029)),
    "forward": ((-0.016, 0.036, 0.016), (-0.029, 0.051, 0.032)),
}
RISES = (54, 72, 86)
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "dynamic": (4, 4, 1, 1.07, 0.12, 0.0025, 2.0, 4.0),
    "jitter": (4, "recorded", 1, 1.07, 0.12, 0.0025, 2.0, 4.0),
    "loaded": (4, 8, 1, 1.18, 0.19, 0.0033, 2.8, 5.5),
}
ARMS = ("landing", "tempo")
ROUTES = ("gap217_offset-117_v79", "gap242_offset36_v81")
BACKGROUNDS = old.BACKGROUNDS


def inject():
    original = old.inject()
    check(original.count("landing::Drive controller;") == 1, "Missing control hook")
    return original.replace("landing::Drive controller;", "tempo::Drive controller;")


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="tempo-drive-") as temp:
        here = Path(temp)
        lib = here / "drive.so"
        source = here / "fixture.cpp"
        if tune:
            header = (
                HEADER.read_text()
                # The terminal cubic was added after parameter selection.
                .replace(
                    "const double tail=.00005*left*left*left;", "const double tail=cap;"
                )
                .replace('#include "../', '#include "')
                .replace(
                    "static constexpr double tuning[]", "inline static double tuning[]"
                )
                .replace("class Drive {", "class Drive { public:")
            )
            (here / "tuning.hpp").write_text(header)
            source.write_text(
                '#include "tuning.hpp"\n'
                + inject()
                + '\nextern "C" void set(const double* a){std::copy_n(a,9,tempo::Drive::tuning);}\n'
            )
        else:
            source.write_text(
                '#include "tempo_rt/drive.hpp"\n'
                + inject()
                + "\n"
                + old.PROBE.read_text().replace("landing::Drive", "tempo::Drive")
            )
        subprocess.run(
            [
                "g++",
                *reach.FLAGS,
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
        if tune:
            dll.set.argtypes = [fp]
            dll.set.restype = None
        else:
            dll.guards.argtypes = [fp, fp, ctypes.c_int]
            dll.guards.restype = ctypes.c_int
        yield dll


def development():
    # Historical calibration only. Pack the same hidden disturbances as Landing.
    history = json.loads(old.REPORT.read_bytes())
    signals, links, _ = old.history()
    jobs = list(old.heldout(history["geometry"], links))
    jobs = [
        r
        for r in jobs
        if r[0]["profile"] in ("dynamic", "jitter", "loaded")
        and r[0]["rise_ms"] != 68
        and r[0]["background"] != "periodic_policy"
    ]
    return jobs, old.pack(tide.previous()["geometry"], jobs, old.SHAPES, signals)


def fit():
    jobs, payload = development()
    pos = np.vstack([r[3][:, :, 0] for r in jobs])
    cuts = np.cumsum([0] + [len(r[3]) for r in jobs])
    start = cuts[:-1] + 160
    end = cuts[1:] - 101
    rx = np.concatenate(
        [i + tide.span.received(job[4]) for i, job in zip(cuts[:-1], jobs, strict=True)]
    )
    candidates = []
    with old.engine() as prior:
        background = old.run(prior, "background", payload)[:, 0:9:3]
        original = old.run(prior, "landing", payload)
    with engine(True) as native:

        def score(z):
            err = 1000 * (z[:, 0:9:3] - background - pos)
            c = np.r_[0.0, np.cumsum(np.mean(err**2, axis=1))]

            def rms(i, j):
                return float(np.sqrt((c[j] - c[i]) / (j - i)).mean())

            tau = z[:, 1:9:3]
            effort = float(np.sqrt(np.mean(tau**2)))
            active = rms(start, end)
            early = rms(start + 20, start + 61)
            after = rms(end, cuts[1:])
            returning = rms(end - 62, end)
            last = np.maximum.reduceat(
                np.where((np.abs(tau[rx]) > 1e-7).any(axis=1), np.arange(len(rx)), 0),
                cuts[:-1],
            )
            release = float(np.abs(tau[rx[last]]).max(axis=1).mean())
            peak_release = float(np.abs(tau[rx[last]]).max())
            vmax = float(abs(tau).max())
            return dict(
                objective=active
                + 0.9 * early
                + 1.25 * after
                + 0.4 * effort
                + 0.3 * returning
                + 2.0 * release
                + 0.45 * peak_release,
                active=active,
                early=early,
                after=after,
                returning=returning,
                effort=effort,
                release=release,
                peak_release=peak_release,
                peak=vmax,
            )

        def evaluate(params):
            native.set(np.asarray(params, float))
            val = score(old.run(native, "landing", payload))
            candidates.append(dict(params=params, **val))
            return val

        p = [1.65, 1.5, 0.65, 0.94, 2.0, 4.0, 34.0, 2.0, 1.0]
        print("baseline", score(original), flush=True)
        best = evaluate(p)
        print("start", best, flush=True)
        for i, grid in (
            (0, [1.0, 1.2, 1.4, 1.85, 2.0, 2.15, 2.35]),
            (7, [1.0, 1.25, 1.5, 1.8, 2.0, 2.2]),
            (1, [0.5, 0.9, 1.2, 1.8, 2.2, 3.0]),
            (2, [0.5, 0.65, 0.95, 1.1, 1.3]),
            (4, [0.65, 1.0, 1.2, 1.6, 2.0]),
            (6, [36.0, 38.0, 40.0, 44.0, 48.0]),
            (5, [2.0, 6.0, 8.0]),
            (8, [0.0, 0.5, 0.75, 1.0]),
            (0, [1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]),
        ):
            for v in grid:
                x = p.copy()
                x[i] = v
                val = evaluate(x)
                if val["objective"] < best["objective"]:
                    best = val
                    p = x
            print(i, p, best, flush=True)
    return dict(
        n=len(jobs),
        selected=p,
        history=candidates,
        baseline=score(original),
        selected_scores=best,
    )


def held_geometry():
    import mujoco as mj

    check(
        digest(arc.SCENE) == arc.SCENE_SHA and digest(arc.META) == arc.META_SHA,
        "G1 source changed",
    )
    m = mj.MjModel.from_binary_path(str(arc.SCENE))
    d = mj.MjData(m)
    meta = dict(s.split("=") for s in arc.META.read_text().splitlines())
    names = ["robot/" + name for name in meta["joint_names"].split(",")]
    for name, angle in zip(names, meta["default_joint_pos"].split(","), strict=True):
        d.joint(name).qpos[0] = float(angle)
    axes = [names[a + 6] for a in arc.AXES]
    idx = [int(m.joint(name).dofadr[0]) for name in axes]
    results = []
    for pose in POSTURES:
        for name, angle in zip(axes, pose, strict=True):
            d.joint(name).qpos[0] = angle
        mj.mj_forward(m, d)
        mass = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, d, mass)
        jac = np.empty((3, m.nv))
        mj.mj_jacBody(m, d, jac, None, int(m.joint(names[5]).bodyid[0]))
        inertia = arc.reduce_mass(mass, jac, idx)
        gravity = np.empty((3, 3))
        for j, name in enumerate(axes):
            samples = []
            for shift in (1.0e-5, -1.0e-5):
                d.joint(name).qpos[0] = pose[j] + shift
                mj.mj_forward(m, d)
                samples.append(d.qfrc_bias[idx].copy())
            d.joint(name).qpos[0] = pose[j]
            gravity[:, j] = (samples[0] - samples[1]) / 2.0e-5
        results.append([inertia.tolist(), gravity.tolist()])
    return results


def history():
    check(
        digest(CAPTURE / "index.json") == INDEX
        and digest(HIST / "summary.json") == HIST_SUMMARY,
        "Different history",
    )
    original = json.loads((CAPTURE / "index.json").read_bytes())["episodes"]
    archived = json.loads((HIST / "summary.json").read_bytes())["episodes"]
    data = {}
    transport = []
    sources = []
    for i, name in enumerate(ROUTES):
        data[i, "stationary"] = np.zeros((500, 4))
        for bg, label in (("periodic_policy", "primary"), ("queued_policy", "both")):
            row = next(
                r
                for r in original
                if r["actor"] == "relay_s2"
                and r["group"] == label
                and r["case"].startswith(name + "_combined")
            )
            path = CAPTURE / row["features"]
            check(digest(path) == row["features_sha256"], "Changed history")
            x = np.fromfile(path, "<f4").reshape(-1, 116)[300:800]
            check(
                len(x) == 500
                and np.all(x[:, 112] == 1)
                and np.allclose(x[:, 111], 8.0)
                and np.max(x[:, 115]) < 52.0,
                "Unexpected source window",
            )
            target = x[:, [24, 27, 28]].astype(float)
            target -= target[0].copy()
            scale = 0.18 / np.max(np.abs(target))
            data[i, bg] = np.column_stack((x[:, 115], scale * target))
            sources.append(
                dict(
                    category=bg,
                    case=row["case"],
                    sha256=row["features_sha256"],
                    scale=scale,
                    start_tick=300,
                )
            )
        route = ("gap223_offset-97", "gap261_offset86")[i]
        row = next(
            r
            for r in archived
            if r["actor"] == "landing_s2"
            and r["group"] == "stress"
            and r["course"] == route
        )
        path = HIST / row["csv"]
        check(digest(path) == row["csv_sha256"], "Transport changed")
        with path.open("rb") as source:
            headers = source.readline().decode().strip().split(",")
            packets = np.loadtxt(
                source,
                delimiter=",",
                max_rows=500,
                usecols=headers.index("packet_seq"),
                dtype=int,
            )
        # Only installations matter. Give superseded sends a delay longer
        # than 16 ms then independently assert the installed index on every tick.
        delay = np.full(len(packets), 20)
        at = np.flatnonzero(np.diff(packets, prepend=0) > 0)
        send = packets[at] - 1
        delay[send] = at - send
        check(
            np.all((delay[send] >= 4) & (delay[send] <= 8))
            and np.array_equal(tide.span.received(delay), np.maximum(0, packets - 1)),
            "Different installation schedule",
        )
        transport.append(delay)
        sources.append(
            dict(
                category="packet_seq",
                case=row["case"],
                sha256=row["csv_sha256"],
                start_tick=0,
            )
        )
    return data, transport, sources


def reference(rise, shape):
    t = np.arange(0, rise + 48 + 124 + 202, 2)
    a, b = np.array(SHAPES[shape])
    result = np.zeros((len(t), 3, 3))
    for start, duration, delta in (
        (0, rise, a),
        (rise, 48, b - a),
        (rise + 48, 124, -b),
    ):
        z = np.clip((t - start) / duration, 0.0, 1.0)
        w = np.column_stack(
            (
                z**3 * (10 - 15 * z + 6 * z**2),
                30 * z**2 * (1 - z) ** 2 * 1000 / duration,
                60 * z * (1 - z) * (1 - 2 * z) * (1000 / duration) ** 2,
            )
        )
        result += delta[None, :, None] * w[:, None, :]
    result[t >= rise + 172] = 0
    check(
        np.all(abs(b - a) <= 0.018001)
        and np.all(abs(result[:, :, 0]) <= [0.035001, 0.055001, 0.043001])
        and np.max(abs(result[:, :, 1])) <= 2.063
        and np.max(abs(result[:, :, 2])) <= 127.1,
        "Unsafe fixture",
    )
    return result


def heldout(geometry, transport):
    for i, name, rise, link, bg in itertools.product(
        range(2), SHAPES, RISES, PROFILES, BACKGROUNDS
    ):
        pre = 160
        target = np.pad(reference(rise, name), ((pre, 0), (0, 0), (0, 0)))
        cfg = PROFILES[link]
        n = len(target)
        delay = transport[i][:n] if link == "jitter" else np.full(n, cfg[1])
        tag = dict(
            pose=i,
            shape=name,
            rise_ms=rise,
            profile=link,
            preload=pre,
            knee_rad=POSTURES[i][1],
            transition_ms=48,
            background=bg,
            budget_ms=8 if cfg[0] else 0,
        )
        yield tag, cfg, geometry[i], target, delay


def evaluate(jobs, payload, prior, native):
    model = tide.previous()["geometry"]
    raw = {
        "landing": old.run(prior, "landing", payload),
        "tempo": old.run(native, "landing", payload),
        "background": old.run(prior, "background", payload),
    }
    offset = 0
    rows = []
    for tag, cfg, g, target, delay in jobs:
        region = slice(offset, offset + len(target))
        pre = tag["preload"]
        offset += len(target)
        base = raw["background"][region]
        rx = tide.span.received(delay)
        check(
            all(np.array_equal(value[region, 11], rx) for value in raw.values()),
            "Received packet mismatch",
        )
        if tag["profile"] == "ideal":
            check(
                np.array_equal(raw["tempo"][region], raw["landing"][region]),
                "Ideal branch changed",
            )
        row = tag.copy()
        k = pre + (tag["rise_ms"] + 172) // 2
        active = np.flatnonzero((rx >= pre) & (rx < k))
        fresh = active[rx[active] != rx[active - 1]]
        row["new_packets"] = int(len(fresh))
        row["active_sends"] = k - pre
        row["install_mean_ms"] = float(2 * (fresh - rx[fresh]).mean())
        for name in ARMS:
            z = raw[name][region]
            check(
                np.array_equal(z[: pre + 1], base[: pre + 1]), "Different backgrounds"
            )
            score = tide.evaluate(z, base, target, tag, rx, model["kd"])
            err = 1000 * (z[:, 0:9:3] - base[:, 0:9:3] - target[:, :, 0])
            score["window_rmse_mrad"] = float(
                np.sqrt(np.mean(err[pre + 20 : pre + 61] ** 2))
            )
            score["installed_rmse_mrad"] = float(
                1000
                * np.sqrt(
                    np.mean(
                        (
                            z[active, 0:9:3]
                            - base[active, 0:9:3]
                            - target[rx[active], :, 0]
                        )
                        ** 2
                    )
                )
            )
            tau = z[:, 1:9:3]
            mapped = tau[rx]
            sent = np.flatnonzero((abs(tau) > 1e-7).any(axis=1))
            applied = np.flatnonzero((abs(mapped) > 1e-7).any(axis=1))
            score["last_sent_nm"] = float(abs(tau[sent[-1]]).max())
            score["last_installed_nm"] = float(abs(mapped[applied[-1]]).max())
            score["release_lead_ms"] = int(2 * (k - sent[-1] - 1))
            score["tail_20ms_installed_step_nm"] = float(
                abs(np.diff(mapped[(rx >= k - 10) & (rx < k + 5)], axis=0)).max()
            )
            cap = np.array([4.0, 4.0, 3.0]) * (
                0.94 if name == "tempo" and tag["budget_ms"] > 0 else 1.0
            )
            score["own_cap_joint_ticks"] = int((abs(tau) >= cap - 1e-5).sum())
            check(np.all(abs(tau) <= cap + 1e-5), "Proposed torque exceeds cap")
            row[name] = score
        rows.append(row)
    return rows


def bench():
    traces, links, sources = history()
    geometry = held_geometry()
    jobs = list(heldout(geometry, links))
    payload = old.pack(tide.previous()["geometry"], jobs, SHAPES, traces)
    with old.engine() as prior, engine() as native:
        ns = np.empty(119 * 40)
        check(native.guards(payload[0], ns, 40) == 0, "Guard contract failure")
        train = evaluate(*development(), prior, native)
        rows = evaluate(jobs, payload, prior, native)
    timing = dict(
        n=len(ns),
        p50_us=float(np.median(ns) / 1000.0),
        p99_us=float(np.percentile(ns, 99) / 1000.0),
        max_us=float(ns.max() / 1000.0),
        over_2ms=int((ns > 2000000).sum()),
    )
    return rows, sources, timing, train, geometry


def summarize(rows):
    out = {}
    for key in ("all", "nonideal", *PROFILES, *BACKGROUNDS, *SHAPES):
        group = [
            r
            for r in rows
            if key in ("all", r["profile"], r["background"], r["shape"])
            or (key == "nonideal" and r["profile"] != "ideal")
        ]
        if not group:
            continue
        result = dict(
            n=len(group),
            new_packets=sum(r["new_packets"] for r in group),
            active_sends=sum(r["active_sends"] for r in group),
            install_mean_ms=float(np.mean([r["install_mean_ms"] for r in group])),
        )
        for name in ARMS:
            stats = {}
            for k in group[0][name]:
                vals = [r[name][k] for r in group]
                if k.endswith("joint_ticks") or k in ("pd_clipped", "motor_clipped"):
                    stats[k] = sum(vals)
                else:
                    stats[k] = np.mean(vals, axis=0).tolist()
            for k in (
                "last_sent_nm",
                "last_installed_nm",
                "tail_20ms_installed_step_nm",
                "max_step_nm",
                "delivered_max_step_nm",
                "reset_step_nm",
                "delivered_reset_step_nm",
                "feedforward_peak_nm",
            ):
                stats["worst_" + k] = np.max(
                    [r[name][k] for r in group], axis=0
                ).tolist()
            result[name] = stats
        deltas = {}
        for k in (
            "last_sent_nm",
            "last_installed_nm",
            "tail_20ms_installed_step_nm",
            "tracking_rmse_mrad",
            "after_rmse_mrad",
            "window_rmse_mrad",
            "installed_rmse_mrad",
            "knee_abs_lag_ms",
            "return_rmse_mrad",
            "delivered_max_step_nm",
            "peak_error_mrad",
            "effort_rms_nm",
            "delivered_reset_step_nm",
        ):
            d = np.array([r["tempo"][k] - r["landing"][k] for r in group])
            deltas[k] = dict(
                mean=float(d.mean()),
                lower=int((d < -1e-8).sum()),
                higher=int((d > 1e-8).sum()),
                worst_delta=float(d.max()),
                worst_case={
                    v: group[int(np.argmax(d))][v]
                    for v in ("pose", "shape", "profile", "rise_ms", "background")
                },
            )
        result["tempo_vs_landing"] = deltas
        out[key] = result
    return out


def study():
    import mujoco

    history_doc = json.loads(tide.REPORT.read_bytes())
    for source, sha in history_doc["sources"].items():
        check(digest(ROOT / source) == sha, "Changed historical fixture")
    check(
        mujoco.__version__ == history_doc["mujoco"]
        and np.allclose(history_doc["geometry"], tide.held_geometry(), atol=1.0e-9),
        "Different validation fixture",
    )
    coeff = fit()
    header = HEADER.read_text()
    frozen = [
        float(v) for v in header.split("double tuning[]{")[1].split("};")[0].split(",")
    ]
    check(coeff["selected"] == frozen, "Calibration drift")
    rows, sources, timing, train, geometry = bench()
    s = summarize(rows)
    hashes = [
        Path(__file__),
        HEADER,
        old.PROBE,
        old.HEADER,
        old.REPORT,
        Path(old.__file__),
        Path(arc.__file__),
        tide.PROBE,
        tide.HEADER,
        tide.REPORT,
        reach.REPORT,
        tide.span.REPORT,
        Path(reach.__file__),
        Path(tide.__file__),
        Path(tide.span.__file__),
        ROOT / "tools/arc_rt/inverse_model.hpp",
        ROOT / "tools/tide_rt/sweep.hpp",
        ROOT / "tools/cadence_rt/dynamic.hpp",
        ROOT / "cpp_deploy/include/servo_stress.hpp",
        ROOT / "cpp_deploy/include/g1_realtime_controller.hpp",
    ]
    return dict(
        summary=s,
        rows=rows,
        history=sources,
        profiles=PROFILES,
        shapes=SHAPES,
        rises_ms=RISES,
        compiler=subprocess.check_output(
            ["g++", "-dumpfullversion"], text=True
        ).strip(),
        flags=reach.FLAGS,
        timing=timing,
        profile_fields=history_doc["profile_fields"],
        mujoco=mujoco.__version__,
        geometry=geometry,
        postures_rad=POSTURES,
        caps_nm=[3.76, 3.76, 2.82],
        ideal_caps_nm=[4, 4, 3],
        slew_nm=0.6,
        sources={path.relative_to(ROOT).as_posix(): digest(path) for path in hashes},
        header_sha256=digest(HEADER),
        source_sha256=digest(Path(__file__)),
        capture_sha256=INDEX,
        landing_summary_sha256=HIST_SUMMARY,
        training=dict(
            **coeff,
            frozen=summarize(train)["all"],
            source="120 historical Landing fixtures. Search precedes the terminal cubic. Frozen development and independent test scores include the cubic.",
        ),
        protocol="Independent three-axis incremental fixture. Actual historical command traces are re-centred and amplitude scaled. Tick 0 is the start of a 320ms baseline preroll. Replay nominal feedforward and proposed feedforward with the exact same hidden plant and subtract a matched background-only trajectory offline. Every profile including the 16ms stress case declares 8ms except ideal, which declares zero and requires exact Landing equality.",
        clocks="Stored action age and historical target changes capture inference queue timing. Jitter reproduces the exact installed indices from two 500Hz historical traces. Any arrivals discarded by the original receiver are superseded in replay. No actual receipt timing or future sensor sample reaches the controller.",
        measures="Time origin is sender trajectory start. Window RMSE is 40..120ms. Tracking spans the commanded profile. Installed RMSE compares the measured increment to the most recently installed target including holds. Return starts at second knot. After covers 202 ms following release. Report arithmetic means per case, counts summed, paired errors tempo minus landing. Historical speed-dependent cap counts denote the Tide internal envelope, not a drive hard limit. Own caps reflect actual arm-specific envelopes. Last sent and installed values use 1e-7 Nm threshold. Tail step covers installed sends from the last 20 ms through 8 ms after release.",
        limits="WSL isolated step times include scheduling delays but exclude policy and motion planning. No real actuator data, contacts, live queue guarantees or flight stability conclusions.",
    )


if __name__ == "__main__":
    result = study()
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["timing"])
    for key, g in result["summary"].items():
        print(
            key,
            *[round(g[k]["tracking_rmse_mrad"], 4) for k in ARMS],
            g["tempo_vs_landing"]["tracking_rmse_mrad"]["lower"],
            g["n"],
        )
