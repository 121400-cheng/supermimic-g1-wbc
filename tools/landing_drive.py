"""Landing short-horizon drive validation on independent coupled joint fixtures."""

from __future__ import annotations
from contextlib import contextmanager
import ctypes
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tools import tide_drive as tide, reach_drive as reach
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/landing_rt/inverse.hpp"
REPORT = ROOT / "review/g1-landing/drive.json"
MODES = (*tide.MODES, "background", "landing")
PROBE = ROOT / "tools/landing_drive_checks.cpp"
CAPTURE = ROOT / "runs/g1_foresight/capture"
INDEX = "c27e4a30fd8dbd654165684cdae702b154ffa274f295d90e135422b8b11a3a92"
HIST = ROOT / "runs/g1_anchor/eval"
HIST_SUMMARY = "3f225a785e0cf0000b37e006ba3888347ccbd2cc0ceeb9cd9b64a1ad21b63bf9"
SHAPES = {
    "small": ((-0.008, 0.015, -0.008), (-0.006, 0.009, -0.004)),
    "reverse": ((-0.015, 0.022, -0.006), (-0.011, 0.013, 0.011)),
    "equal": ((-0.018, 0.029, -0.023), (-0.018, 0.029, -0.023)),
    "high": ((-0.032, 0.055, -0.041), (-0.024, 0.039, -0.026)),
    "forward": ((-0.025, 0.044, 0.021), (-0.034, 0.053, 0.039)),
}
RISES = (52, 68, 84)
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "dynamic": (4, 4, 1, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "jitter": (4, "recorded", 1, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "loaded": (4, 8, 1, 1.24, 0.22, 0.0035, 3.0, 5.9),
}
ARMS = ("position", "tide", "landing")
ROUTES = ("gap201_offset78_v82", "gap274_offset126_v83")
BACKGROUNDS = ("stationary", "periodic_policy", "queued_policy")


def inject():
    source = tide.PROBE.read_text()
    pieces = [
        ("enabled>4", "enabled>5"),
        (
            "int lag,dynamic;",
            """int lag,dynamic;
          const double rise=*input++;
          std::array<double,6> path{};
          for(double& d:path)d=*input++;
          landing::Drive controller;""",
        ),
        (
            "for (int i=0;i<3;++i) {\n            const int j=ids[i];\n            const float nominal",
            """const double age=*input++;
        if(age>=0.)x[115]=static_cast<float>(age);
        for (int i=0;i<3;++i) {
            if(age>=0.)background[k][i]=*input++;
            const int j=ids[i];
            const float nominal""",
        ),
        (
            "ff[k]=enabled==3?",
            """ff[k]=enabled==5?controller.step(x,cfg,lag?8.f:0.f,q[k],dq,ddq,true,path,rise,2.*(k-preload)):
          enabled==3?""",
        ),
    ]
    for a, b in pieces:
        check(source.count(a) == 1, "Fixture changed")
        source = source.replace(a, b)
    return source


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="landing-drive-") as temp:
        here = Path(temp)
        lib = here / "drive.so"
        source = here / "fixture.cpp"
        if tune:
            header = (
                HEADER.read_text()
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
                + '\nextern "C" void set(const double* a){std::copy_n(a,5,landing::Drive::tuning);}\n'
            )
        else:
            source.write_text(
                '#include "landing_rt/inverse.hpp"\n'
                + inject()
                + "\n"
                + PROBE.read_text()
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


def pack(model, jobs, shapes, traces=None):
    packed = [tide.pack(model, [r])[0] for r in jobs]
    data = [packed[0][:9]]
    for r, x in zip(jobs, packed, strict=True):
        tag = r[0]
        n = len(r[3])
        records = x[-10 * n :].reshape(n, 10)
        signals = (
            traces[(tag["pose"], tag["background"])][:n] if traces else -np.ones((n, 1))
        )
        data.extend(
            (
                x[9:10],
                np.array(
                    [tag["rise_ms"], *shapes[tag["shape"]][0], *shapes[tag["shape"]][1]]
                ),
                x[10 : -10 * n],
                np.column_stack((records, signals)).ravel(),
            )
        )
    return (
        np.concatenate(data).astype(np.float64),
        len(jobs),
        sum(len(r[3]) for r in jobs),
    )


def run(dll, mode, payload):
    data, count, n = payload
    out = np.empty((n, 12))
    rc = dll.simulate(MODES.index(mode), count, data, out)
    check(not rc and np.isfinite(out).all(), f"Bench failed {rc}")
    return out


def training():
    rows = list(reach.jobs(json.loads(reach.REPORT.read_bytes())["geometry"]))
    return [
        r
        for r in rows
        if r[0]["profile"] != "ideal"
        and r[0]["rise_ms"] != 67
        and r[0]["shape"] != "steady"
    ]


def fit():
    model = tide.previous()["geometry"]
    jobs = training()
    payload = pack(model, jobs, reach.SHAPES)
    pos = np.vstack([r[3][:, :, 0] for r in jobs])
    slices = np.cumsum([0] + [len(r[3]) for r in jobs])
    start = slices[:-1] + np.array([r[0]["preload"] for r in jobs])
    end = slices[1:] - 101
    with engine(True) as native:
        previous = run(native, "background", payload)[:, 0:9:3]

        def evaluate(params):
            native.set(np.asarray(params, float))
            z = run(native, "landing" if params[0] >= 0 else "tide", payload)
            err = 1000 * (z[:, 0:9:3] - previous - pos)
            c = np.r_[0.0, np.cumsum(np.mean(err**2, axis=1))]

            def rms(i, j):
                return np.sqrt((c[j] - c[i]) / (j - i)).mean()

            effort = np.sqrt(np.mean(z[:, 1:9:3] ** 2))
            active = rms(start, end)
            window = rms(start + 20, start + 61)
            after = rms(end, slices[1:])
            vmax = np.abs(z[:, 1:9:3]).max()
            return np.array(
                [
                    active + 0.9 * window + 1.25 * after + 0.4 * effort,
                    active,
                    window,
                    after,
                    effort,
                    vmax,
                ]
            )

        p = [1.0, 1.5, 0.25, 0.90, 1.2]
        print("before", evaluate([-1.0, 1.0, 0.0, 1.0, 0.0]), flush=True)
        best = evaluate(p)
        print("start", best, flush=True)
        for i, grid in (
            (2, [0.08, 0.16, 0.4, 0.6, 0.8, 1.0]),
            (0, [0.5, 0.75, 1.25, 1.5]),
            (3, [0.85, 0.95, 1.0]),
            (1, [0.35, 0.7, 1.0, 2.0, 3.0]),
            (4, [0.4, 0.8, 1.0, 1.4]),
            (2, [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]),
        ):
            for v in grid:
                x = p.copy()
                x[i] = v
                val = evaluate(x)
                if val[0] < best[0]:
                    best = val
                    p = x
            print(i, p, best, flush=True)
        return p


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
            x = np.fromfile(path, "<f4").reshape(-1, 116)[600:1100]
            check(
                len(x) == 500
                and np.all(x[:, 112] == 1)
                and np.allclose(x[:, 111], 8.0)
                and np.max(x[:, 115]) < 52.0,
                "Unexpected source window",
            )
            target = x[:, [24 + 6, 27 + 6, 28 + 6]].astype(float)
            target -= target[0].copy()
            scale = 0.18 / np.max(np.abs(target))
            data[i, bg] = np.column_stack((x[:, 115], scale * target))
            sources.append(
                dict(
                    category=bg,
                    case=row["case"],
                    sha256=row["features_sha256"],
                    scale=scale,
                    start_tick=600,
                )
            )
        route = ("gap219_offset107", "gap273_offset76")[i]
        row = next(
            r
            for r in archived
            if r["actor"] == "confirm_s2"
            and r["group"] == "jitter"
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
            knee_rad=tide.POSTURES[i][1],
            transition_ms=48,
            background=bg,
            budget_ms=8 if cfg[0] else 0,
        )
        yield tag, cfg, geometry[i], target, delay


def bench():
    model = tide.previous()["geometry"]
    traces, links, sources = history()
    geometry = json.loads(tide.REPORT.read_bytes())["geometry"]
    jobs = list(heldout(geometry, links))
    payload = pack(model, jobs, SHAPES, traces)
    with engine() as dll:
        ns = np.empty(119 * 40)
        check(dll.guards(payload[0], ns, 40) == 0, "Guard contract failure")
        raw = {k: run(dll, k, payload) for k in (*ARMS, "background")}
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
                np.array_equal(raw["tide"][region], raw["landing"][region]),
                "Ideal branch changed",
            )
        row = tag.copy()
        k = pre + (tag["rise_ms"] + 172) // 2
        active = np.flatnonzero((rx >= pre) & (rx < k))
        fresh = active[rx[active] != rx[active - 1]]
        row["new_packets"] = int(len(fresh))
        row["active_sends"] = k - pre
        row["install_mean_ms"] = float(2 * (fresh - rx[fresh]).mean())
        row["source_age_mean_ms"] = float(
            traces[tag["pose"], tag["background"]][pre:k, 0].mean()
        )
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
            row[name] = score
        rows.append(row)
    timing = dict(
        n=len(ns),
        p50_us=float(np.median(ns) / 1000.0),
        p99_us=float(np.percentile(ns, 99) / 1000.0),
        max_us=float(ns.max() / 1000.0),
        over_2ms=int((ns > 2000000).sum()),
    )
    return rows, sources, timing


def summarize(rows):
    out = {}
    for key in ("all", "nonideal", *PROFILES, *BACKGROUNDS, *SHAPES):
        group = [
            r
            for r in rows
            if key in ("all", r["profile"], r["background"], r["shape"])
            or (key == "nonideal" and r["profile"] != "ideal")
        ]
        result = dict(
            n=len(group),
            new_packets=sum(r["new_packets"] for r in group),
            active_sends=sum(r["active_sends"] for r in group),
            install_mean_ms=float(np.mean([r["install_mean_ms"] for r in group])),
            source_age_mean_ms=float(np.mean([r["source_age_mean_ms"] for r in group])),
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
            d = np.array([r["landing"][k] - r["tide"][k] for r in group])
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
        result["landing_vs_tide"] = deltas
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
    check(coeff == frozen, "Calibration drift")
    rows, sources, timing = bench()
    s = summarize(rows)
    hashes = [
        Path(__file__),
        HEADER,
        PROBE,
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
        geometry=history_doc["geometry"],
        postures_rad=tide.POSTURES,
        caps_nm=[4, 4, 3],
        slew_nm=0.6,
        sources={path.relative_to(ROOT).as_posix(): digest(path) for path in hashes},
        header_sha256=digest(HEADER),
        source_sha256=digest(Path(__file__)),
        capture_sha256=INDEX,
        anchor_summary_sha256=HIST_SUMMARY,
        training=dict(
            n=len(training()),
            coefficients=coeff,
            source="128 historical Reach cases. Coordinate search on nonideal profiles, rises 50/88, excluding the steady path. Validation uses separate joint configurations, rises, paths and background signals.",
        ),
        protocol="Independent three-axis incremental fixture. Actual historical command traces are re-centred and amplitude scaled. Tick 0 is the start of a 320ms baseline preroll. Replay nominal feedforward and proposed feedforward with the exact same hidden plant and subtract a matched background-only trajectory offline. Every profile including the 16ms stress case declares 8ms except ideal, which declares zero and requires exact Tide equality.",
        clocks="Stored action age and historical target changes capture inference queue timing. Jitter reproduces the exact installed indices from two 500Hz historical traces. Any arrivals discarded by the original receiver are superseded in replay. No actual receipt timing or future sensor sample reaches the controller.",
        measures="Time origin is sender trajectory start. Window RMSE is 40..120ms. Tracking spans the commanded profile. Installed RMSE compares the measured increment to the most recently installed target including holds. Return starts at second knot. After covers 202 ms following release. Report arithmetic means per case, counts summed, paired errors landing minus tide. Historical speed-dependent cap counts denote the Tide internal envelope, not a Landing hard limit.",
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
            g["landing_vs_tide"]["tracking_rmse_mrad"]["lower"],
            g["n"],
        )
