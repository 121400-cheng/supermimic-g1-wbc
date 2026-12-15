"""Pulse actual servo feedback and bounded dual-ended correction in a matched incremental fixture."""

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
    accord_drive as accord,
    strata_drive as prior,
    pact_drive as pact,
    tempo_drive as tempo,
    landing_drive as old,
    tide_drive as tide,
    reach_drive as reach,
    arc_inverse as arc,
)
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/pulse_rt/link.hpp"
PROBE = ROOT / "tools/pulse_drive_checks.cpp"
REPORT = ROOT / "review/g1-pulse/drive.json"
MODES = {
    "background": 4,
    "landing": 5,
    "strata": 7,
    "pact": 10,
    "send": 11,
    "listen": 13,
    "unobserved": 14,
    "accord": 15,
    "pulse": 12,
}
ARMS = ("landing", "strata", "pact", "accord", "send", "listen", "unobserved", "pulse")
CAPTURE, INDEX = old.CAPTURE, old.INDEX
HIST = ROOT / "runs/g1_pact/eval"
HIST_SUMMARY = "a5b827cf81bdfdf39f77b8c303497a09d0277ff1cf7b6f45668a1b2491d515d2"
BACKGROUNDS = old.BACKGROUNDS
ROUTES = ("gap217_offset-117_v79", "gap242_offset36_v81")
POSTURES = ((-0.364, 0.681, -0.247), (-0.585, 0.983, -0.337))
RISES = (62, 84)
SHAPES = {
    "small": ((-0.008, 0.017, -0.006), (-0.013, 0.025, -0.010)),
    "reverse": ((-0.018, 0.029, 0.006), (-0.024, 0.038, -0.011)),
    "equal": ((-0.023, 0.034, -0.019), (-0.023, 0.034, -0.019)),
    "high": ((-0.032, 0.054, -0.039), (-0.025, 0.041, -0.031)),
    "forward": ((-0.016, 0.034, 0.014), (-0.029, 0.049, 0.031)),
}
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "dynamic": (4, 4, 1, 1.08, 0.12, 0.0025, 2.1, 4.7),
    "jitter": (4, "recorded", 1, 1.08, 0.12, 0.0025, 2.1, 4.7),
    "loaded": (5, 9, 1, 1.27, 0.24, 0.0033, 3.0, 6.2),
    "burst": (4, "switch", 1, 1.13, 0.18, 0.0029, 2.6, 5.4),
    "mixed": (6, "random", 1, 1.22, 0.21, 0.0032, 2.9, 5.8),
}


def inject():
    source = (
        accord.inject().replace("accord::", "pulse::").replace("ablate::", "pulse::")
    )
    edits = [
        ("enabled>14", "enabled>15"),
        (
            "pulse::Receiver observed_only;",
            "pulse::Receiver observed_only; accord::Sender beforeTx; accord::Receiver beforeRx;",
        ),
        ("enabled==12||enabled==14", "enabled==12||enabled==14||enabled==15"),
        (
            "ff[k]=enabled!=10?",
            "ff[k]=enabled==15?beforeTx.step(q[k],original,0,phase,int(rise),phase>=0&&phase<rise+172):enabled!=10?",
        ),
        (
            "else tx.commit(ff[k]);",
            "else if(enabled==15)beforeTx.commit(ff[k]);else tx.commit(ff[k]);",
        ),
        (
            "auto ff_rx=enabled==14?",
            """
        if ((enabled==12 || enabled==13) && t>=0 && t<rise+172) {
            std::array<float,29> pos{},speed{},cmd{};
            for(int i=0;i<3;++i){
                const int j=ids[i];
                const double origin=i==1?knee:0.;
                pos[j]=float(origin+a[k][i]);speed[j]=float(vel[k][i]);
                cmd[j]=float(origin+background[rx][i]+q[rx][j]);
            }
            rx_peer.observe(pos,speed,cmd);
        }
        auto ff_rx=enabled==15?beforeRx.step(q[rx],ff[rx],0,t,int(rise),2*(k-rx),rx!=before,t>=0&&t<rise+172):
           enabled==14?""",
        ),
        (
            "else rx_peer.commit(ff_rx);",
            "else if(enabled==15)beforeRx.commit(ff_rx);else rx_peer.commit(ff_rx);",
        ),
        (
            "*output++=refused;",
            """*output++=refused;
        for(int i=0;i<3;++i)*output++=a[k+1][i]-background[rx][i]-q[rx][ids[i]];""",
        ),
    ]
    for key, val in edits:
        check(source.count(key) == 1, "Changed Accord fixture")
        source = source.replace(key, val)
    return source


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="pulse-drive-") as tmp:
        here = Path(tmp)
        h = HEADER.read_text()
        if tune:
            # A mutable calibration array must never alias the production
            # constexpr under C++ GNU-unique symbol interposition across DSOs.
            h = h.replace("namespace pulse {", "namespace pulse_calibrate {")
            h = h.replace("inline constexpr double tuning[]", "inline double tuning[]")
        (here / "link.hpp").write_text(h)
        source = here / "run.cpp"
        source.write_text(
            '#include "link.hpp"\n#include "accord_rt/link.hpp"\n#include "pact_rt/link.hpp"\n#include "strata_rt/receiver.hpp"\n#include "tempo_rt/drive.hpp"\n#include "landing_rt/inverse.hpp"\n'
            + (inject().replace("pulse::", "pulse_calibrate::") if tune else inject())
            + (
                '\nextern "C" void set(const double* a){std::copy_n(a,27,pulse_calibrate::detail::tuning);}\n'
                if tune
                else ""
            )
        )
        if not tune:
            with source.open("a") as f:
                f.write("\n" + PROBE.read_text())
        lib = here / "drive.so"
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
            dll.guards.argtypes = [fp, ctypes.c_int]
            dll.guards.restype = ctypes.c_int
        yield dll


def run(dll, mode, payload):
    data, count, n = payload
    out = np.empty((n, 23))
    rc = dll.simulate(MODES[mode], count, data, out)
    check(not rc and np.isfinite(out).all(), f"Failed bench {rc}")
    return out


def development():
    geom = json.loads(accord.REPORT.read_bytes())["geometry"]
    traces, links, _ = accord.history()
    jobs = [
        r
        for r in accord.heldout(geom, links)
        if r[0]["profile"] not in ("ideal", "nominal")
        and r[0]["background"] != "stationary"
        and r[0]["rise_ms"] == 68
    ]
    return jobs, old.pack(tide.previous()["geometry"], jobs, accord.SHAPES, traces)


def fit():
    jobs, payload = development()
    pos = np.vstack([r[3][:, :, 0] for r in jobs])
    cuts = np.cumsum([0] + [len(r[3]) for r in jobs])
    rx = np.concatenate(
        [i + tide.span.received(r[4]) for i, r in zip(cuts[:-1], jobs, strict=True)]
    )
    start = cuts[:-1] + 160
    end = cuts[1:] - 101
    history = []
    installed_ref = np.array(
        [
            np.argmax(pos[rx[lo:hi], 1])
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)
        ]
    )
    indices = np.array(
        [
            np.arange(-24, 60) + lo + p
            for p, lo in zip(installed_ref, cuts[:-1], strict=True)
        ]
    )
    with engine(True) as dll:
        base = run(dll, "background", payload)[:, 0:9:3]

        def score(z):
            motion = z[:, 0:9:3] - base
            s = 1000.0 * (motion - pos)
            e = 1000.0 * (motion - pos[rx])

            def rms(x, lo, hi):
                c = np.r_[0.0, np.cumsum(np.mean(x * x, axis=1))]
                return float(np.sqrt((c[hi] - c[lo]) / (hi - lo)).mean())

            sender = rms(s, start, end)
            early = rms(s, start + 20, start + 61)
            after = rms(s, end, cuts[1:])
            installed = rms(e, np.searchsorted(rx, start), np.searchsorted(rx, end))
            tau = z[:, 12:15]
            peak = np.abs(np.diff(tau, axis=0, prepend=0)).max(axis=1)
            worst = float(peak.max())
            mean = float(np.maximum.reduceat(peak, cuts[:-1]).mean())
            high = float((np.abs(np.diff(tau, axis=0)) > 0.950001).sum() / len(jobs))
            medium = float((np.abs(np.diff(tau, axis=0)) > 0.600001).sum() / len(jobs))
            loaded = np.array([r[0]["profile"] == "loaded" for r in jobs])
            late = rms(
                e, np.searchsorted(rx, start[loaded]), np.searchsorted(rx, end[loaded])
            )
            peak_ms = 2.0 * np.mean(np.abs(np.argmax(motion[indices, 1], axis=1) - 24))
            first = np.searchsorted(rx, start)
            full = rms(1000 * z[:, 20:23], first, np.searchsorted(rx, end))
            early_full = rms(1000 * z[:, 20:23], first, first + 80)
            knee = rms(1000 * z[:, 21:22], first, first + 80)
            # Whole-curve fit to installed knee targets. Positive lag indicates late response.
            phase = float(
                np.mean(
                    [
                        abs(accord.phase_ms(motion[lo:hi, 1], pos[rx[lo:hi], 1]))
                        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)
                    ]
                )
            )
            loss = (
                installed * 2.0
                + sender * 0.55
                + early * 0.25
                + late * 0.25
                + after * 0.35
                + phase * 0.32
                + peak_ms * 0.018
                + full * 1.6
                + early_full * 0.9
                + knee * 0.4
                + mean * 0.60
                + worst * 0.09
                + high * 0.14
                + medium * 0.017
                + 0.65 * max(0.0, phase - 6.20)
                + 0.5 * max(0.0, mean - 1.30)
                + 0.35 * max(0.0, high - 1.30)
                + 1.2 * max(0.0, installed - 3.28)
            )
            return dict(
                full=full,
                early_full=early_full,
                knee=knee,
                phase=phase,
                peak_ms=peak_ms,
                high=high,
                medium=medium,
                loaded=late,
                loss=loss,
                installed=installed,
                sender=sender,
                early=early,
                after=after,
                step=mean,
                worst=worst,
            )

        original = {
            a: score(run(dll, a, payload))
            for a in ("landing", "strata", "pact", "accord")
        }
        print(original, flush=True)

        def evaluate(p):
            dll.set(np.array(p, float))
            result = score(run(dll, "pulse", payload))
            history.append(dict(p=p, **result))
            return result

        p = [
            0.0,
            0.25,
            0.45,
            0.0,
            0.0,
            0.0,
            0.90,
            0.90,
            0.90,
            0.40,
            0.95,
            0.35,
            0.0,
            0.2,
            0.2,
            0.10,
            0.60,
            0.8,
            0.05,
            0.15,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.80,
        ]
        best = evaluate(p)
        print("initial", p, best, flush=True)
        for i, grid in (
            (10, [0.65, 0.75, 0.95]),
            (26, [0.6, 0.95, 1.3]),
            *[(i, [0.0, 0.08, 0.33, 0.55, 0.75]) for i in (1, 0, 2)],
            (18, [0.0, 0.025, 0.04, 0.06]),
            (19, [0.04, 0.12, 0.20, 0.30]),
            *[(i, [0.25, 0.55, 0.75, 1.0]) for i in (7, 6, 8)],
            *[(i, [0.0, 0.45, 0.75, 1.0]) for i in (24, 23, 25)],
            (9, [0.0, 0.3, 0.5, 0.9]),
            (15, [0.0, 0.15, 0.5, 0.7]),
            (11, [0.0, 0.18, 0.35]),
            (12, [0.0, 0.06, 0.2]),
            (13, [0.0, 0.20, 0.45]),
            (14, [0.03, 0.20, 0.35]),
            (17, [0.0, 0.15, 0.55, 0.8]),
            (16, [0.4, 0.5, 0.575]),
            *[(i, [0.015, 0.05]) for i in (21, 20, 22)],
            *[(i, [0.0, 0.03, 0.12, 0.25, 0.45]) for i in (1, 0, 2)],
            *[(i, [0.0, 4.0, 10.0, 15.0, 24.0]) for i in (4, 3, 5)],
            (18, [0.0, 0.01, 0.03, 0.05]),
            (19, [0.05, 0.08, 0.15]),
            (10, [0.7, 0.8, 0.9, 0.95]),
            (26, [0.62, 0.8, 0.95, 1.3]),
        ):
            for x in grid:
                q = p.copy()
                q[i] = x
                val = evaluate(q)
                if val["loss"] < best["loss"]:
                    p = q
                    best = val
        print("selected", p, best, flush=True)
    return dict(n=len(jobs), selected=p, baselines=original, history=history)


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
            x = np.fromfile(path, "<f4").reshape(-1, 116)[405:905]
            check(
                len(x) == 500
                and np.all(x[:, 112] == 1)
                and np.allclose(x[:, 111], 8.0)
                and np.max(x[:, 115]) < 52.0,
                "Unexpected source window",
            )
            target = x[:, [30, 33, 34]].astype(float)
            target -= target[0].copy()
            scale = 0.18 / np.max(np.abs(target))
            data[i, bg] = np.column_stack((x[:, 115], scale * target))
            sources.append(
                dict(
                    category=bg,
                    case=row["case"],
                    sha256=row["features_sha256"],
                    scale=scale,
                    start_tick=405,
                )
            )
        route = ("gap227_offset-103", "gap241_offset96")[i]
        row = next(
            r
            for r in archived
            if r["actor"] == "fusion_s1"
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
        if link == "jitter":
            delay = transport[i][:n]
        elif link == "burst":
            # Fifteen slow sends, then 20 fast sends.
            # Pose offsets move the discontinuity relative to the peak.
            delay = np.where((np.arange(n) + i * 5 + 12) % 35 < 15, 12, 4)
        elif link == "mixed":
            delay = np.random.default_rng(138511 + 41 * i + rise).integers(4, 13, n)
        else:
            delay = np.full(n, cfg[1])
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


def phase_ms(actual, desired):
    """Positive means the measured motion trails the installed target."""
    # At these lags, both ends of the target are padded by zeros. Maximizing
    # the correlation is equivalent to minimizing square tracking error.
    mid = len(actual) - 1
    corr = np.correlate(actual, desired, mode="full")[mid - 15 : mid + 16]
    j = int(np.argmax(corr))
    frac = 0.0
    if 0 < j < 30:
        a, b, c = corr[j - 1 : j + 2]
        if 2 * b > a + c:
            frac = 0.5 * (c - a) / (2 * b - a - c)
    return 2.0 * float(j - 15 + frac)


METRICS = """servo_rmse_mrad servo_first_160_ms_mrad servo_first_knee_mrad servo_knee_rmse_mrad
    installed_rmse_mrad installed_axis_rmse_mrad installed_return_rmse_mrad installed_abs_phase_ms
    installed_knee_abs_lag_ms tracking_rmse_mrad window_rmse_mrad after_rmse_mrad
    delivered_max_step_nm above_950_joint_ticks above_600_joint_ticks delivered_cap_joint_ticks
    max_step_nm feedforward_peak_nm delivered_peak_nm pd_clipped motor_clipped
    sender_veto_joint_ticks veto_joint_ticks sender_reduced_joint_ticks reduced_joint_ticks
    held_reduced_joint_ticks raw_delivery_step_nm transit_step_nm""".split()


def evaluate(jobs, payload, native):
    model = tide.previous()["geometry"]
    raw = {k: run(native, k, payload) for k in MODES}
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
                all(
                    np.array_equal(raw[k][region], raw["landing"][region]) for k in ARMS
                ),
                "Ideal branch changed",
            )
        row = tag.copy()
        k = pre + (tag["rise_ms"] + 172) // 2
        active = np.flatnonzero((rx >= pre) & (rx < k))
        fresh = active[rx[active] != rx[active - 1]]
        row["new_packets"] = int(len(fresh))
        row["active_sends"] = k - pre
        row["install_mean_ms"] = float(2 * (fresh - rx[fresh]).mean())
        row["held_ticks"] = int(len(active) - len(fresh))
        row["max_age_ms"] = int(2 * np.max(active - rx[active]))
        row["max_phase_skip_ms"] = int(2 * np.max(rx[fresh] - rx[fresh - 1]))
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
            authorized = z[:, 16:19]
            check(
                np.all(abs(tau) <= abs(authorized)) and np.all(tau * authorized >= 0.0),
                "Increased sender authority",
            )
            sender_change = abs(authorized - tau) > 1.0e-6
            if name not in ("send", "pact", "accord", "pulse", "unobserved"):
                check(not sender_change.any(), "Unexpected sender correction")
            score["sender_reduced_joint_ticks"] = int(sender_change.sum())
            score["sender_veto_joint_ticks"] = int(z[:, 19].sum())
            score["max_sender_reduction_nm"] = float(abs(tau - authorized).max())
            packet = tau[rx]
            mapped = z[:, 12:15]
            check(
                np.all(np.abs(mapped) <= np.abs(packet))
                and np.all(mapped * packet >= 0),
                "Increased authority",
            )
            change = abs(mapped - packet) > 1.0e-6
            if name in ("landing",):
                check(not change.any(), "Control baseline changed")
            rate = abs(np.diff(mapped, axis=0, prepend=0.0))
            score["delivered_max_step_nm"] = float(rate.max())
            score["delivered_peak_nm"] = np.max(np.abs(mapped), axis=0).tolist()
            score["delivered_effort_nm"] = float(np.sqrt(np.mean(mapped[active] ** 2)))
            score["delivered_cap_joint_ticks"] = int(
                (np.abs(mapped) >= np.array([4.0, 4.0, 3.0]) - 1.0e-5).sum()
            )
            score["reduced_joint_ticks"] = int(change.sum())
            score["held_reduced_joint_ticks"] = int(
                change[active[rx[active] == rx[active - 1]]].sum()
            )
            score["veto_joint_ticks"] = int(z[:, 15].sum())
            score["above_600_joint_ticks"] = int((rate > 0.600001).sum())
            score["above_950_joint_ticks"] = int((rate > 0.950001).sum())
            unshaped = authorized[rx]
            check(
                np.all(abs(mapped) <= abs(unshaped))
                and np.all(mapped * unshaped >= 0.0),
                "End-to-end authority",
            )
            score["max_receiver_reduction_nm"] = float(abs(mapped - packet).max())
            score["raw_delivery_step_nm"] = float(
                abs(np.diff(unshaped, axis=0, prepend=0.0)).max()
            )
            score["transit_step_nm"] = float(
                abs(np.diff(packet, axis=0, prepend=0.0)).max()
            )
            sign = (np.roll(mapped, 1, axis=0) * mapped) < 0
            score["sign_flip_above_950_joint_ticks"] = int(
                (sign & (rate > 0.950001)).sum()
            )
            if name != "landing" and tag["budget_ms"]:
                # A rate excursion must have followed a narrower permission
                # or a sign change. Growth in the permitted direction is bounded.
                before = np.roll(mapped, 1, axis=0)
                check(
                    not np.any(
                        (rate > 0.950001)
                        & (abs(mapped) > abs(before))
                        & (mapped * before >= 0.0)
                    ),
                    "Unexpected growth",
                )
            diff = 1000 * (z[:, 0:9:3] - base[:, 0:9:3] - target[rx, :, 0])
            score["installed_axis_rmse_mrad"] = np.sqrt(
                np.mean(diff[active] ** 2, axis=0)
            ).tolist()
            score["installed_return_rmse_mrad"] = float(
                np.sqrt(np.mean(diff[active[rx[active] >= k - 62]] ** 2))
            )
            score["installed_peak_mrad"] = float(np.abs(diff[active]).max())
            check(np.all(abs(tau) <= [4.0, 4.0, 3.0]), "Proposed torque exceeds cap")
            # Use the received target and physical motion sampled at the same
            # tick. Midpoint resolves equal-height plateaus without bias to
            # the first or latest packet.
            knee = target[rx, 1, 0]
            peak = np.flatnonzero(abs(knee - knee.max()) <= 1e-10)
            center = 0.5 * (peak[0] + peak[-1])
            actual = z[:, 3] - base[:, 3]
            lag = 2.0 * (np.argmax(actual) - center)
            score["installed_knee_shift_ms"] = float(lag)
            score["installed_knee_abs_lag_ms"] = float(abs(lag))
            score["installed_phase_ms"] = phase_ms(actual, knee)
            score["installed_abs_phase_ms"] = abs(score["installed_phase_ms"])
            score["peak_onset_abs_ms"] = float(
                2 * abs(np.argmax(actual) - np.argmax(knee))
            )

            def rms(x):
                return 1000.0 * float(np.sqrt(np.mean(x * x)))

            score["servo_rmse_mrad"] = rms(z[active, 20:23])
            score["servo_first_160_ms_mrad"] = rms(z[active[:80], 20:23])
            score["servo_first_knee_mrad"] = rms(z[active[:80], 21])
            score["servo_early_mrad"] = rms(z[active[:50], 20:23])
            score["servo_knee_rmse_mrad"] = rms(z[active, 21])
            row[name] = {key: score[key] for key in METRICS}
        rows.append(row)
    return rows


def bench():
    traces, links, sources = history()
    geometry = held_geometry()
    jobs = list(heldout(geometry, links))
    payload = old.pack(tide.previous()["geometry"], jobs, SHAPES, traces)
    with engine() as native:
        samples = np.empty((2, 120 * 50))
        ns = samples.reshape(-1)
        code = native.guards(ns, 50)
        check(not code, f"Receiver contract failure {code}")
        train = evaluate(*development(), native)
        rows = evaluate(jobs, payload, native)
    timing = {
        name: dict(
            n=len(ns),
            p50_us=float(np.median(ns) / 1000.0),
            p99_us=float(np.percentile(ns, 99) / 1000.0),
            max_us=float(ns.max() / 1000.0),
            over_2ms=int((ns > 2000000).sum()),
        )
        for name, ns in zip(("receiver", "sender"), samples, strict=True)
    }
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
            held_ticks=sum(r["held_ticks"] for r in group),
            max_age_ms=max(r["max_age_ms"] for r in group),
            max_phase_skip_ms=max(r["max_phase_skip_ms"] for r in group),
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
                "delivered_max_step_nm",
                "max_step_nm",
                "feedforward_peak_nm",
                "delivered_peak_nm",
                "raw_delivery_step_nm",
                "transit_step_nm",
                "servo_rmse_mrad",
                "servo_first_160_ms_mrad",
                "servo_first_knee_mrad",
            ):
                stats["worst_" + k] = np.max(
                    [r[name][k] for r in group], axis=0
                ).tolist()
            result[name] = stats
        for baseline in (
            "landing",
            "strata",
            "pact",
            "accord",
            "send",
            "listen",
            "unobserved",
        ):
            deltas = {}
            for k in (
                "installed_rmse_mrad",
                "tracking_rmse_mrad",
                "installed_abs_phase_ms",
                "installed_knee_abs_lag_ms",
                "servo_rmse_mrad",
                "servo_first_160_ms_mrad",
                "servo_first_knee_mrad",
                "servo_knee_rmse_mrad",
                "delivered_max_step_nm",
            ):
                d = np.array([r["pulse"][k] - r[baseline][k] for r in group])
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
            result["pulse_vs_" + baseline] = deltas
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
    selected = min(coeff["history"], key=lambda sample: sample["loss"])
    for key, field in (
        ("installed", "installed_rmse_mrad"),
        ("sender", "tracking_rmse_mrad"),
        ("step", "delivered_max_step_nm"),
        ("full", "servo_rmse_mrad"),
        ("early_full", "servo_first_160_ms_mrad"),
        ("knee", "servo_first_knee_mrad"),
        ("phase", "installed_abs_phase_ms"),
    ):
        value = np.mean([r["pulse"][field] for r in train])
        check(
            abs(selected[key] - value) < 1.0e-8,
            f"Calibration and native replay disagree on {field}: {selected[key]} vs {value}",
        )
    s = summarize(rows)
    hashes = [
        Path(__file__),
        HEADER,
        PROBE,
        accord.HEADER,
        accord.REPORT,
        Path(accord.__file__),
        pact.HEADER,
        pact.REPORT,
        Path(pact.__file__),
        prior.HEADER,
        prior.REPORT,
        Path(prior.__file__),
        tempo.HEADER,
        tempo.REPORT,
        Path(tempo.__file__),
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
        sender_caps_nm=[4, 4, 3],
        sender_slew_nm=0.6,
        receiver_nominal_step_nm=0.60,
        receiver_catchup_step_nm=0.95,
        receiver_gap_nm=0.95,
        sources={path.relative_to(ROOT).as_posix(): digest(path) for path in hashes},
        header_sha256=digest(HEADER),
        source_sha256=digest(Path(__file__)),
        capture_sha256=INDEX,
        pact_summary_sha256=HIST_SUMMARY,
        training=dict(
            **coeff,
            frozen=summarize(train)["all"],
            source="100 historical Accord fixtures. Rise 68 ms, dynamic, recorded, loaded, burst and mixed schedules, periodic and queued backgrounds. Score includes post-step full tracking, incremental tracking, knee timing, maximum change and counts above 0.6 and 0.95 Nm.",
        ),
        arms={
            "landing": "Landing sender and no correction",
            "strata": "Landing sender and Strata receiver",
            "accord": "Accord on both ends",
            "pulse": "Pulse on both ends including local servo feedback",
            "unobserved": "Pulse without local observation, matching the predictor mode",
            "send": "Pulse sender and Strata receiver",
            "listen": "Landing sender and Pulse receiver with local feedback",
            "pact": "Pact on both ends, historical dual-ended baseline",
        },
        protocol="Independent three-axis incremental fixture. Actual historical command traces are re-centred and amplitude scaled. Tick 0 is the start of a 320ms baseline preroll. Replay nominal feedforward and proposed feedforward with the exact same hidden plant and subtract a matched background-only trajectory offline. Every profile including the 18ms loaded case and 8–24ms random and burst cases declares 8ms except ideal, which declares zero and requires exact Landing equality.",
        clocks="Stored action age and historical target changes capture inference queue timing. Jitter reproduces the exact installed indices from two 500Hz historical traces. Any arrivals discarded by the original receiver are superseded in replay. A receiver knows current applied packet age and sender phase. Sender observes no future receipt or sensor observations. The Pulse receiver can optionally use the pre-step q, dq and installed full position command available at the servo, as does the final margin check. Both accepted and vetoed FF are committed.",
        phase="Whole knee trace versus installed target, correlation maximum over +/-30 ms with parabolic interpolation, positive means measured motion is late. Test metric only. No phase realignment for RMSE.",
        measures="Servo RMSE uses the full installed target with background and the post-step state. Incremental RMSE uses the matched no-increment control and the state at the start of the tick for comparison to historical reports. Time origin is sender trajectory start. Window RMSE is 40..120ms. Tracking spans the commanded profile. Installed RMSE compares the measured increment to the most recently installed target including holds. Return starts at second knot. After covers 202 ms following release. Report arithmetic means per case, counts summed, paired errors Pulse minus each baseline. Delivered statistics are taken from final receiver outputs, including holds. Installed peak timing uses the midpoint of equal maxima and the first actual motion maximum. The other effort and slew counts refer to sends. Raw delivery step replays the current arm unshaped authorization on its own packet schedule, excluding feedback changes across arms.",
        limits="WSL isolated step times include scheduling delays but exclude policy and motion planning. No real actuator data, contacts, live queue guarantees or flight stability conclusions.",
    )


if __name__ == "__main__":
    result = study()
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_bytes(
        (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    print(result["timing"])
    for key, g in result["summary"].items():
        print(
            key,
            *[round(g[k]["installed_rmse_mrad"], 4) for k in ARMS],
            g["pulse_vs_strata"]["installed_rmse_mrad"]["lower"],
            g["n"],
        )
