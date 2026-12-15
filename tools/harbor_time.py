"""Fixed-snapshot and wall-paced SIL of the isolated Harbor timing overlay."""

import argparse
import os
from pathlib import Path
import platform
from subprocess import DEVNULL, run
from tempfile import TemporaryDirectory

import numpy as np

from tools import eval_confluence as ec
from tools.bridge_review import group
from tools.eval_bridge import (
    ev,
    ac,
    sha,
    check,
    require,
    write_json,
    replay_choice,
    FIELDS,
)

ROOT = Path("/tmp/g1_harbor_time")
BIN = (
    ROOT
    / "native/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_harbor_time_sim"
)
OUT = Path("review/g1-harbor")
REFERENCE = ec.OUT / "routes.json"
MODES = ("base", "fast")
FAULTS = ("prior", "stale", "edge", "expired")
COLS = """tick packet fresh arrival_ms timeout fallback holding_backup held
planPost planRead planBlocked planAdmit planDrop planAge wallMs mismatch
solveUs alternateUs raced ready cfAccept cfLead cfActive cfSignature
queueNs primaryCpuNs readNs altCpuNs orphanReleased stalePrimary refusedAlt""".split()


def summary(values, limit):
    a = np.asarray(values)
    require(
        a.ndim == 1 and len(a) and np.isfinite(a).all() and (a >= 0).all(),
        "Invalid trace",
    )
    return dict(
        n=len(a),
        p50=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        peak=float(a.max()),
        over=int((a > limit).sum()),
    )


def timings(path, n):
    t = ac.columns(
        path.read_bytes(), "tick begin controller fast finished write cpu".split()
    )
    release = t["tick"] * 2_000_000
    require(
        np.array_equal(t["tick"], np.arange(n))
        and np.all(
            np.diff(
                np.stack(
                    [release]
                    + [
                        t[f]
                        for f in ("begin", "controller", "fast", "finished", "write")
                    ]
                ),
                axis=0,
            )
            >= 0
        ),
        "Clock discontinuity",
    )
    elapsed = t["write"] - t["begin"]
    dt = t["write"] - release
    cpu = t["cpu"]
    samples = dict(
        start=t["begin"] - release,
        elapsed=elapsed,
        cpu=cpu,
        offcpu=np.maximum(0, elapsed - cpu),
        reflex=t["finished"] - t["fast"],
        telemetry_rx_write=t["write"] - t["finished"],
        deadline=dt,
    )
    late = dt > 2_000_000
    # Exclusive buckets. The residual includes preemption, clock cost and blocking.
    bucket = np.select(
        [samples["start"] >= 2_000_000, cpu > 2_000_000, elapsed > 2_000_000],
        [1, 2, 3],
        default=4,
    )
    classes = {
        name: int(np.sum(late & (bucket == k)))
        for k, name in enumerate(("already_late", "cpu", "elapsed", "combined"), 1)
    }
    boundaries = np.flatnonzero(np.diff(np.r_[False, late, False]))
    classes["max_burst"] = int((boundaries[1::2] - boundaries[::2]).max(initial=0))
    return {k: a / 1000 for k, a in samples.items()}, classes


def requests(d):
    rows = []
    for i in np.flatnonzero(d["planPost"] + d["planRead"]):
        if d["planPost"][i]:
            require(not rows or "drop" in rows[-1], "Busy mailbox overwritten")
            obs, _ = replay_choice("pulse", d["arrival_ms"], d["packet"], int(i))
            require(
                obs == [int(d[k][i]) for k in FIELDS[:5]], "Noncausal packet feedback"
            )
            rows.append(dict(tick=int(i), history=obs))
        if d["planRead"][i]:
            require(bool(rows) and "drop" not in rows[-1], "Read without request")
            r = rows[-1]
            age = int(d["planAge"][i])
            drop = int(d["planDrop"][i])
            preferred = bool(d["cfAccept"][i])
            wall = float(d["wallMs"][i])
            ready = bool(d["ready"][i])
            require(
                age == 2 * (i - r["tick"])
                and bool(d["planAdmit"][i]) == (drop == 0)
                and (
                    drop
                    or max(age, wall) <= 10
                    and not d["mismatch"][i]
                    and not d["stalePrimary"][i]
                )
                and (not preferred or ready)
                and ready == bool(d["cfActive"][i])
                and d["cfLead"][i] == (3 if preferred else 6)
                and (not ready or d["raced"][i] and not d["refusedAlt"][i]),
                "Unsafe read",
            )
            r.update(
                age_ms=age,
                wall_ms=wall,
                drop=drop,
                preferred=preferred,
                signature=int(d["cfSignature"][i]),
                ready=ready,
                raced=bool(d["raced"][i]),
                primary_bad=bool(d["stalePrimary"][i]),
                refused=bool(d["refusedAlt"][i]),
                queue_us=float(d["queueNs"][i] / 1000),
                cpu_us=float(d["primaryCpuNs"][i] / 1000),
                solve_us=float(d["solveUs"][i]),
                read_us=float(d["readNs"][i] / 1000),
                alt_cpu_us=float(d["altCpuNs"][i] / 1000),
                alt_solve_us=float(d["alternateUs"][i]),
            )
    return rows


def trial(root, case, seed, scene, mode, live, schedule):
    with TemporaryDirectory(dir=root) as temp:
        dst = Path(temp)
        files = {k: dst / ("episode" + ext) for k, ext in ev.sim.FILES.items()}
        probe = dst / "probe"
        env = os.environ.copy()
        env["HARBOR_TIME"] = mode
        env.pop("HARBOR_PROBE", None)
        if not live and mode == "fast":
            env["HARBOR_PROBE"] = str(probe)
        times = "live"
        if not live:
            times = dst / "schedule.ns"
            latencies = ev.pv.old.schedule(schedule, "timed", seed, case)
            times.write_text(
                "".join(f"{a} {b}\n" for a, b in latencies), encoding="ascii"
            )
        actor = "cfworker" if live else "cfjoint"
        args = [
            BIN,
            root / (case["course"] + ".mjb"),
            root / ("relay_" + seed + ".onnx"),
            root / "meta.txt",
            str(case["duration_s"]),
            str(case["speed_cm_s"] / 100),
            "0",
            "0",
            "0.73",
            files["csv"],
            *case["flags"],
            "--response",
            actor + "@" + str(case["budget_ms"]),
            "--diagnostics",
            files["diag"],
            "--pose-log",
            files["pose"],
            "--servo-report",
            files["servo_file"],
            "--drive-profile",
            "dynamic",
            "--drive-report",
            files["drive_file"],
            "--durations",
            times,
            "--fallback",
            root / ("lead_" + seed + ".onnx"),
        ]
        load_before = os.getloadavg()[0]
        run(args, env=env, stdout=DEVNULL, check=True, timeout=75)
        score = ev.pv.old.relay.prior.stride
        ep = score.command_score(
            dict(
                case,
                **score.old.score(files["csv"], case, scene["gaps_m"]),
                actor=actor + "_" + seed,
            )
        )
        diag = files["diag"].read_bytes()
        d = ac.columns(diag, COLS + FIELDS[:5])
        n = len(d["tick"])
        require(
            n > 0
            and np.array_equal(d["tick"], np.arange(n))
            and files["pose"].stat().st_size == (n + 1) * 37 * 8,
            "Incomplete trace",
        )
        servo = ev.read(files["servo_file"])
        if live and ep["stop"] and not servo["play_offset"]:
            # Watchdog can terminate the run before the first nonzero target.
            # Preserve this failure, explicitly flag the missing excitation and
            # check all remaining physical bounds. Never score it as a pass.
            friction = servo["friction_active"]
            require(
                not ep["passed"]
                and servo["half_width_mrad"] == 2
                and servo["passive_fraction"] == 0.0025
                and servo["smoothing_rad_s"] == 0.2
                and servo["joint_ticks"] == 29 * n
                and servo["bypass"] == 29
                and servo["play_held"] == servo["peak_offset_rad"] == 0
                and 0 <= friction <= 29 * (n - 1)
                and 0 <= servo["peak_friction_nm"] <= 0.0025 * 139 + 1.0e-12
                and (
                    servo["dissipation_j"] > 0
                    if friction
                    else servo["dissipation_j"] == 0
                ),
                "Invalid aborted servo report",
            )
        else:
            ev.sim.check_servo(servo, "combined", n, ep["stop"])
        motor = ev.read(files["drive_file"])
        require(
            motor["joint_ticks"] == 29 * n
            and not motor["invalid_inputs"]
            and motor["peak_output_ratio"] <= 1.000001,
            "Motor audit",
        )
        row = dict(
            load1_start=load_before,
            load1_end=os.getloadavg()[0],
            key=case["case"] + "/" + seed,
            mode=mode,
            ticks=n,
            hashes={ev.sim.HASHES[k]: sha(f) for k, f in files.items()},
            requests=requests(d),
            repeat_packet=int(np.sum((d["packet"] > 0) & (d["fresh"] == 0))),
            **{
                key: int(np.sum(d[key]))
                for key in (
                    "timeout",
                    "fallback",
                    "holding_backup",
                    "held",
                    "planBlocked",
                    "orphanReleased",
                )
            },
            **{key: ep[key] for key in ("passed", "clean_pass", "fall", "stop")},
        )
        if live:
            row["no_play_excitation"] = not bool(servo["play_offset"])
            if row["no_play_excitation"]:
                row["incomplete_servo"] = servo
            samples, row["late"] = timings(Path(str(files["diag"]) + ".wall"), n)
            row["timing_us"] = {k: summary(t, 2000) for k, t in samples.items()}
            return row, samples
        if probe.exists():
            row["probe"] = load_probes(probe)
        return row, diag


def load_probes(path):
    results = []
    for line in path.read_text().splitlines():
        *values, residual = line.split()
        (
            generation,
            tick,
            alt,
            rep,
            fast,
            signature,
            cpu,
            wall,
            stage,
            reason,
            variant,
            trials,
            wrench,
            installed,
        ) = map(int, values)
        require(cpu > 0 and wall > 0 and 0 <= float(residual) < 1e-7, "Probe bounds")
        results.append(
            [
                generation,
                tick,
                alt,
                rep,
                fast,
                signature,
                cpu,
                wall,
                stage,
                reason,
                variant,
                trials,
                wrench,
                installed,
                float(residual),
            ]
        )
    return results


def compare_diag(a, b):
    h = a.splitlines()[0]
    require(h == b.splitlines()[0], "Schema mismatch")
    names = h.decode("ascii").split(",")
    if a == b:
        return {}
    left, right = [np.loadtxt(buf.splitlines()[1:], delimiter=",") for buf in (a, b)]
    require(left.shape == right.shape, "Timing replay length")
    delta = np.max(np.abs(left - right), axis=0)
    return {names[i]: float(v) for i, v in enumerate(delta) if v != 0}


def main(study):
    live = study != "fixed"
    native = sha(BIN)
    frozen = ev.read(REFERENCE)
    base = group(frozen["rows"])
    cases = [c for c in frozen["protocol"]["cases"].values() if c["group"] == "stress"]
    require(
        len(cases) == 6 and all(c["dynamic"] for c in cases), "Stress contract changed"
    )
    schedule = ev.pv.old.timings()
    rows = []
    streams = {m: [] for m in MODES}
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-clock-") as temp:
        root = Path(temp)
        _, _, scenes = ec.prepare(root, [(c, "s1") for c in cases])
        require(scenes == frozen["protocol"]["scenes"], "Scenes changed")
        for i, c in enumerate(cases):
            for j, seed in enumerate(ev.SEEDS):
                if study == "busy" and j != i % 2:
                    continue
                diagnostics = {}
                reverse = live and (i if study == "busy" else i + j) % 2
                for m in MODES[::-1] if reverse else MODES:
                    row, sample = trial(
                        root, c, seed, scenes[c["course"]], m, live, schedule
                    )
                    print(row["key"], m, row["ticks"], row.get("late", {}), flush=True)
                    rows.append(row)
                    if live:
                        streams[m].append(sample)
                    else:
                        ref = base["cfjoint"][row["key"]]
                        require(
                            all(row["hashes"][k] == ref[k] for k in ec.ep.PHYSICAL),
                            "Physical trace drift",
                        )
                        diagnostics[m] = sample
                        if m == "fast":
                            row["diagnostic_max_abs"] = compare_diag(
                                diagnostics["base"], sample
                            )
                            print(row["diagnostic_max_abs"], flush=True)
        if not live:
            case = cases[0]
            for m in FAULTS:
                row, _ = trial(
                    root, case, "s1", scenes[case["course"]], m, False, schedule
                )
                if m in ("edge", "stale"):
                    ref = base["cfbase"][row["key"]]
                    require(
                        all(row["hashes"][k] == ref[k] for k in ec.ep.PHYSICAL),
                        "Fallback changed primary",
                    )
                rows.append(row)
                print(m, row["requests"][:1], flush=True)
    check(BIN, native)
    data = dict(
        study=study,
        native=native,
        reference=sha(REFERENCE),
        kernel=platform.release(),
        cpus=sorted(os.sched_getaffinity(0)),
        rows=rows,
        sources={
            p.as_posix(): sha(p)
            for p in [
                Path("tools/harbor_time.py"),
                *sorted(Path("tools/harbor_rt").glob("*.*")),
                *sorted(Path("tools/confluence_parallel").glob("*.*")),
            ]
        },
    )
    if live:
        data["timing_us"] = {
            m: {
                k: summary(np.concatenate([s[k] for s in values]), 2000)
                for k in values[0]
            }
            for m, values in streams.items()
        }
    write_json(OUT / f"time_{study}.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["fixed", "busy", "live"], default="fixed")
    main(parser.parse_args().study)
