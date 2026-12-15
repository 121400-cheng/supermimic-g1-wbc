"""Accord incremental state prediction and bounded dual-ended correction in a matched incremental fixture."""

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
    strata_drive as prior,
    pact_drive as pact,
    tempo_drive as tempo,
    landing_drive as old,
    tide_drive as tide,
    reach_drive as reach,
    arc_inverse as arc,
)
from tools.arc_inverse import ROOT, check, digest

HEADER = ROOT / "tools/accord_rt/link.hpp"
PROBE = ROOT / "tools/accord_drive_checks.cpp"
REPORT = ROOT / "review/g1-accord/drive.json"
MODES = {
    "background": 4,
    "landing": 5,
    "strata": 7,
    "pact": 10,
    "send": 11,
    "listen": 13,
    "no_model": 14,
    "accord": 12,
}
ARMS = ("landing", "strata", "pact", "send", "listen", "no_model", "accord")
CAPTURE, INDEX = old.CAPTURE, old.INDEX
HIST = ROOT / "runs/g1_pact/eval"
HIST_SUMMARY = "a5b827cf81bdfdf39f77b8c303497a09d0277ff1cf7b6f45668a1b2491d515d2"
BACKGROUNDS = old.BACKGROUNDS
ROUTES = ("gap201_offset78_v82", "gap261_offset-101_v80")
POSTURES = ((-0.398, 0.73, -0.265), (-0.611, 1.048, -0.37))
RISES = (60, 68, 80)
SHAPES = {
    "small": ((-0.009, 0.016, -0.007), (-0.012, 0.023, -0.011)),
    "reverse": ((-0.014, 0.026, 0.008), (-0.021, 0.036, -0.010)),
    "equal": ((-0.022, 0.035, -0.022), (-0.022, 0.035, -0.022)),
    "high": ((-0.033, 0.053, -0.041), (-0.022, 0.037, -0.030)),
    "forward": ((-0.018, 0.039, 0.016), (-0.028, 0.051, 0.030)),
}
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "dynamic": (4, 4, 1, 1.11, 0.13, 0.0025, 2.3, 4.5),
    "jitter": (4, "recorded", 1, 1.11, 0.13, 0.0025, 2.3, 4.5),
    "loaded": (5, 11, 1, 1.30, 0.27, 0.0034, 3.2, 6.1),
    "burst": (4, "switch", 1, 1.16, 0.17, 0.003, 2.7, 5.2),
    "mixed": (6, "random", 1, 1.20, 0.23, 0.0030, 2.9, 5.6),
}


def inject():
    source = pact.inject()
    changes = [
        ("enabled>11", "enabled>14"),
        (
            "pact::Receiver receive;",
            "pact::Receiver receive; accord::Sender tx; accord::Receiver rx_peer; ablate::Receiver observed_only;",
        ),
        (
            "(enabled==8||enabled==10||enabled==11)",
            "(enabled==10||enabled==11||enabled==12||enabled==14)",
        ),
        (
            "ff[k]=send.step(",
            "ff[k]=enabled!=10?tx.step(q[k],original,0,phase,int(rise),phase>=0&&phase<rise+172):send.step(",
        ),
        (
            "send.commit(ff[k]);",
            "if(enabled==10)send.commit(ff[k]);else tx.commit(ff[k]);",
        ),
        (
            "auto ff_rx=(enabled==9||enabled==10)?",
            """auto ff_rx=enabled==14?observed_only.step(q[rx],ff[rx],0,t,int(rise),2*(k-rx),rx!=before,t>=0&&t<rise+172):
             enabled>=12?rx_peer.step(q[rx],ff[rx],0,t,int(rise),2*(k-rx),rx!=before,t>=0&&t<rise+172):enabled==10?""",
        ),
        (
            "else receive.commit(ff_rx);",
            "else if(enabled==10)receive.commit(ff_rx);else if(enabled==14)observed_only.commit(ff_rx);else rx_peer.commit(ff_rx);",
        ),
    ]
    for key, val in changes:
        check(source.count(key) == 1, "Changed Pact fixture")
        source = source.replace(key, val)
    return source


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="accord-drive-") as tmp:
        here = Path(tmp)
        h = HEADER.read_text()
        # One-factor ablation. Disable the prediction error term in a temporary
        # copy, leaving the three phase gains, sender and all bounds unchanged.
        term = "tuning[i]*miss*"
        check(h.count(term) == 1, "Changed model correction")
        (here / "ablate.hpp").write_text(
            h.replace("namespace accord {", "namespace ablate {").replace(
                term, "0.*miss*"
            )
        )
        if tune:
            # A mutable calibration array must never alias the production
            # constexpr under C++ GNU-unique symbol interposition across DSOs.
            h = h.replace("namespace accord {", "namespace accord_calibrate {")
            h = h.replace("inline constexpr double tuning[]", "inline double tuning[]")
        (here / "link.hpp").write_text(h)
        source = here / "run.cpp"
        source.write_text(
            '#include "link.hpp"\n#include "ablate.hpp"\n#include "pact_rt/link.hpp"\n#include "strata_rt/receiver.hpp"\n#include "tempo_rt/drive.hpp"\n#include "landing_rt/inverse.hpp"\n'
            + (inject().replace("accord::", "accord_calibrate::") if tune else inject())
            + (
                '\nextern "C" void set(const double* a){std::copy_n(a,27,accord_calibrate::detail::tuning);}\n'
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
    out = np.empty((n, 20))
    rc = dll.simulate(MODES[mode], count, data, out)
    check(not rc and np.isfinite(out).all(), f"Failed bench {rc}")
    return out


def development():
    geom = json.loads(pact.REPORT.read_bytes())["geometry"]
    signals, links, _ = pact.history()
    jobs = [
        r
        for r in pact.heldout(geom, links)
        if r[0]["profile"] not in ("ideal", "dynamic")
        and r[0]["background"] != "periodic_policy"
        and r[0]["rise_ms"] != 66
    ]
    return jobs, old.pack(tide.previous()["geometry"], jobs, pact.SHAPES, signals)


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
            loss = (
                installed * 3.0
                + sender * 0.7
                + early * 0.5
                + after * 0.45
                + late * 0.45
                + peak_ms * 0.023
                + mean * 0.085
                + worst * 0.008
                + high * 0.006
            )
            return dict(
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
            a: score(run(dll, a, payload)) for a in ("landing", "strata", "pact")
        }
        print(original, flush=True)

        def evaluate(p):
            dll.set(np.array(p, float))
            result = score(run(dll, "accord", payload))
            history.append(dict(p=p, **result))
            return result

        p = [
            48.0,
            80.0,
            34.0,
            7.0,
            9.0,
            6.0,
            0.02,
            0.0,
            0.02,
            0.12,
            0.12,
            0.12,
            0.0,
            0.02,
            0.02,
            0.45,
            0.25,
            0.10,
            1.10,
            0.22,
            0.05,
            0.04,
            0.15,
            0.08,
            0.0,
            0.0,
            0.0,
        ]
        best = evaluate(p)
        print("initial", p, best, flush=True)
        for i, grid in (
            (18, [0.92, 1.0, 1.19, 1.31]),
            (19, [0.0, 0.10, 0.30, 0.50]),
            *[(i, [0.0, 12.0, 35.0, 70.0, 115.0, 170.0]) for i in (1, 2, 0)],
            *[(i, [0.0, 4.0, 11.0, 17.0, 24.0]) for i in (4, 5, 3)],
            *[(i, [-9.0, -4.0, 3.0, 7.0, 11.0]) for i in (25, 26, 24)],
            *[(i, [0.0, 0.05, 0.20, 0.38, 0.60]) for i in (10, 11, 9, 7, 6, 8)],
            *[(i, [0.0, 0.015, 0.04, 0.10]) for i in (13, 12, 14)],
            (15, [0.0, 0.2, 0.65, 0.85]),
            (16, [0.0, 0.1, 0.45, 0.65]),
            (17, [0.0, 0.05, 0.2]),
            (20, [0.0, 0.01, 0.10, 0.18]),
            (21, [0.0, 0.01, 0.12, 0.20]),
            (22, [0.03, 0.08, 0.25]),
            (23, [0.01, 0.03, 0.2]),
            *[(i, [0.0, 12.0, 35.0, 70.0, 115.0, 170.0]) for i in (1, 2, 0)],
            *[(i, [1.0, 3.0, 6.0, 9.0, 18.0]) for i in (1, 0, 2)],
            *[(i, [0.45, 0.72, 0.82, 0.95]) for i in (10, 9, 11)],
            *[(i, [-20.0, -8.0, -2.0, 6.0, 14.0, 25.0]) for i in (25, 24, 26)],
            *[(i, [0.0, 1.0, 3.0, 6.0, 12.0, 20.0]) for i in (1, 0, 2)],
            *[(i, [0.0, 2.0, 5.0, 12.0, 18.0, 28.0]) for i in (4, 3, 5)],
            (15, [0.1, 0.30, 0.48]),
            (16, [0.08, 0.22, 0.33]),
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
                if r["actor"] == "cadence_s2"
                and r["group"] == label
                and r["case"].startswith(name + "_combined")
            )
            path = CAPTURE / row["features"]
            check(digest(path) == row["features_sha256"], "Changed history")
            x = np.fromfile(path, "<f4").reshape(-1, 116)[380:880]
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
                    start_tick=380,
                )
            )
        route = ("gap213_offset109", "gap267_offset115")[i]
        row = next(
            r
            for r in archived
            if r["actor"] == "duplex_s2"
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
            # Thirteen slow sends, then 18 fast sends.
            # Pose offsets move the discontinuity relative to the peak.
            delay = np.where((np.arange(n) + i * 7 + 13) % 31 < 13, 12, 4)
        elif link == "mixed":
            delay = np.random.default_rng(79137 + 19 * i + rise).integers(4, 13, n)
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
            if name not in ("send", "pact", "accord", "no_model"):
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
            resets = int(np.flatnonzero(rx >= k)[0])
            score["delivered_max_step_nm"] = float(rate.max())
            score["delivered_reset_step_nm"] = float(rate[resets].max())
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
            if (
                name in ("strata", "listen", "send", "pact", "accord", "no_model")
                and tag["budget_ms"]
            ):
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
            sent = np.flatnonzero((abs(tau) > 1e-7).any(axis=1))
            applied = np.flatnonzero((abs(mapped) > 1e-7).any(axis=1))
            score["last_sent_nm"] = float(abs(tau[sent[-1]]).max())
            score["last_installed_nm"] = float(abs(mapped[applied[-1]]).max())
            score["release_lead_ms"] = int(2 * (k - sent[-1] - 1))
            score["tail_20ms_installed_step_nm"] = float(
                abs(np.diff(mapped[(rx >= k - 10) & (rx < k + 5)], axis=0)).max()
            )
            check(np.all(abs(tau) <= [4.0, 4.0, 3.0]), "Proposed torque exceeds cap")
            # Keep only sender quantities used to derive the paired diagnostics.
            for key in (
                "at_speed_cap_joint_ticks",
                "knee_lag_ms",
                "late_rmse_mrad",
                "knee_at_apex_mrad",
                "motor_peak_nm",
                "rms_by_axis_mrad",
                "high_joint_ticks",
                "first_knot_error_mrad",
                "second_knot_error_mrad",
            ):
                del score[key]
            # Use the received target and physical motion sampled at the same
            # tick. Midpoint resolves equal-height plateaus without bias to
            # the first or latest packet. Also retain the first-maximum clock.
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
            row[name] = score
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
                "last_sent_nm",
                "last_installed_nm",
                "tail_20ms_installed_step_nm",
                "max_step_nm",
                "delivered_max_step_nm",
                "reset_step_nm",
                "delivered_reset_step_nm",
                "feedforward_peak_nm",
                "delivered_peak_nm",
                "max_sender_reduction_nm",
                "max_receiver_reduction_nm",
                "raw_delivery_step_nm",
                "transit_step_nm",
                "installed_peak_mrad",
            ):
                stats["worst_" + k] = np.max(
                    [r[name][k] for r in group], axis=0
                ).tolist()
            result[name] = stats
        for baseline in ("landing", "strata", "pact", "send", "listen", "no_model"):
            deltas = {}
            for k in (
                "last_sent_nm",
                "last_installed_nm",
                "tail_20ms_installed_step_nm",
                "tracking_rmse_mrad",
                "after_rmse_mrad",
                "window_rmse_mrad",
                "installed_rmse_mrad",
                "installed_return_rmse_mrad",
                "installed_peak_mrad",
                "delivered_effort_nm",
                "knee_abs_lag_ms",
                "installed_knee_abs_lag_ms",
                "installed_abs_phase_ms",
                "peak_onset_abs_ms",
                "return_rmse_mrad",
                "delivered_max_step_nm",
                "peak_error_mrad",
                "effort_rms_nm",
                "delivered_reset_step_nm",
            ):
                d = np.array([r["accord"][k] - r[baseline][k] for r in group])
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
            result["accord_vs_" + baseline] = deltas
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
    ):
        value = np.mean([r["accord"][field] for r in train])
        check(
            abs(selected[key] - value) < 1.0e-8,
            f"Calibration and native replay disagree on {field}: {selected[key]} vs {value}",
        )
    s = summarize(rows)
    hashes = [
        Path(__file__),
        HEADER,
        PROBE,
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
        receiver_gap_nm=0.75,
        sources={path.relative_to(ROOT).as_posix(): digest(path) for path in hashes},
        header_sha256=digest(HEADER),
        source_sha256=digest(Path(__file__)),
        capture_sha256=INDEX,
        pact_summary_sha256=HIST_SUMMARY,
        training=dict(
            **coeff,
            frozen=summarize(train)["all"],
            source="200 historical Pact fixtures. Rises 58/78ms, nominal, jitter, loaded, burst and mixed schedules, stationary and queued backgrounds. Loss includes installed, sender, early, after, loaded RMSE, local first-maximum timing and installed step maxima and counts above .95 Nm.",
        ),
        arms={
            "landing": "Landing sender and no correction",
            "strata": "Landing sender and Strata receiver",
            "accord": "Accord on both ends",
            "no_model": "Accord on both ends with predictive tracking error term zeroed",
            "send": "Accord sender and Strata receiver",
            "listen": "Landing sender and Accord receiver",
            "pact": "Pact on both ends, historical dual-ended baseline",
        },
        protocol="Independent three-axis incremental fixture. Actual historical command traces are re-centred and amplitude scaled. Tick 0 is the start of a 320ms baseline preroll. Replay nominal feedforward and proposed feedforward with the exact same hidden plant and subtract a matched background-only trajectory offline. Every profile including the 22ms loaded case and 8–24ms random and burst cases declares 8ms except ideal, which declares zero and requires exact Landing equality.",
        clocks="Stored action age and historical target changes capture inference queue timing. Jitter reproduces the exact installed indices from two 500Hz historical traces. Any arrivals discarded by the original receiver are superseded in replay. A receiver knows current applied packet age and sender phase. Sender observes no future receipt or sensor observations. Only the final headroom veto sees current servo measurements. Both accepted and vetoed FF are committed.",
        phase="Whole knee trace versus installed target, correlation maximum over +/-30 ms with parabolic interpolation, positive means measured motion is late. Test metric only. No phase realignment for RMSE.",
        measures="Time origin is sender trajectory start. Window RMSE is 40..120ms. Tracking spans the commanded profile. Installed RMSE compares the measured increment to the most recently installed target including holds. Return starts at second knot. After covers 202 ms following release. Report arithmetic means per case, counts summed, paired errors Accord minus each baseline. Delivered statistics are taken from final receiver outputs, including holds. Installed peak timing uses the midpoint of equal maxima and the first actual motion maximum. The other effort and slew counts refer to sends. Raw delivery step replays the current arm unshaped authorization on its own packet schedule, excluding feedback changes across arms. Last sent and installed values use 1e-7 Nm threshold. Tail step covers installed sends from the last 20 ms through 8 ms after release.",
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
            g["accord_vs_strata"]["installed_rmse_mrad"]["lower"],
            g["n"],
        )
