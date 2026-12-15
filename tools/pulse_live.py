"""Wall-paced native controller benchmark with concurrent policy and planning workers."""

from pathlib import Path
import subprocess
import tempfile
import argparse
import os
import platform
import numpy as np
from tools import eval_pulse as ep, pulse_screen as screen
from tools.eval_pulse import ev, ac, require, check, sha, write_json

ARMS = ("mirror", "workerbase", "worker")
CASES = (
    ("gap215_offset-102_v81_both", "s1"),
    ("gap244_offset-98_v82_stress", "s2"),
    ("gap265_offset-115_v80_both", "s1"),
)


def stats(array):
    require(np.isfinite(array).all() and len(array) > 0, "No timing samples")
    return dict(
        n=len(array),
        p50=float(np.median(array)),
        p99=float(np.percentile(array, 99)),
        peak=float(array.max()),
        over=int((array > 2000).sum()),
    )


def trial(root, c, seed, arm, scene):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dst = Path(tmp)
        files = {k: dst / ("run" + ext) for k, ext in ev.sim.FILES.items()}
        drive = "dynamic" if c["dynamic"] else "nominal"
        args = [
            root / "screen/g1_span_sim",
            root / (c["course"] + ".mjb"),
            root / ("relay_" + seed + ".onnx"),
            root / "meta.txt",
            str(c["duration_s"]),
            str(c["speed_cm_s"] / 100),
            "0",
            "0",
            "0.73",
            files["csv"],
            *c["flags"],
            "--response",
            arm + "@" + str(c["budget_ms"]),
            "--diagnostics",
            files["diag"],
            "--pose-log",
            files["pose"],
            "--servo-report",
            files["servo_file"],
            "--drive-profile",
            drive,
            "--drive-report",
            files["drive_file"],
            "--durations",
            "live",
            "--fallback",
            root / ("lead_" + seed + ".onnx"),
        ]
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, timeout=50)
        stride = ev.pv.old.relay.prior.stride
        score = stride.old.score(files["csv"], c, scene["gaps_m"])
        row = stride.command_score(dict(c, **score, actor=arm + "_" + seed))
        times = ac.columns(
            Path(str(files["diag"]) + ".wall").read_bytes(),
            ["tick", "begin", "controller", "fast", "finished", "write"],
        )
        n = len(times["tick"])
        require(
            np.array_equal(times["tick"], np.arange(n))
            and files["pose"].stat().st_size == (n + 1) * 37 * 8,
            "Bad tick count",
        )
        row["ticks"] = n
        ev.sim.check_servo(ev.read(files["servo_file"]), "combined", n, row["stop"])
        motor = ev.read(files["drive_file"])
        require(
            motor["joint_ticks"] == 29 * n
            and not motor["invalid_inputs"]
            and motor["peak_output_ratio"] <= 1.000001,
            "Drive violation",
        )
        for k, h in ev.HASHES.items():
            row[k] = files[k].name
            row[h] = sha(files[k])
        result = screen.metrics(dst, row, arm)
        data = dict(
            fast=times["finished"] - times["fast"],
            control=times["finished"] - times["controller"],
            loop=times["write"] - times["begin"],
            deadline=times["write"] - 2000000 * times["tick"],
        )
        for k, v in data.items():
            require(np.all(v >= 0), k + " clock")
            data[k] = v / 1000
        return result, data


def run(smoke):
    binary = screen.BINARY
    native = sha(binary)
    rows = []
    raw = {k: [] for k in ARMS}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as name:
        root = Path(name)
        spec = screen.prepare(root)
        cases = {c["case"]: c for c in spec["protocol"]["cases"]}
        for j, (key, s) in enumerate(CASES[:1] if smoke else CASES):
            for arm in ("worker",) if smoke else ARMS[j:] + ARMS[:j]:
                check(binary, native)
                c = cases[key]
                v, t = trial(root, c, s, arm, spec["scenes"][c["course"]])
                v["timing_us"] = {k: stats(a) for k, a in t.items()}
                rows.append(v)
                raw[arm].append(t)
                print(
                    key,
                    arm,
                    v["plans"],
                    v["drops"],
                    v["timing_us"]["fast"],
                    v["events"],
                    flush=True,
                )
    if not smoke:
        check(binary, native)
        totals = {
            a: {k: stats(np.concatenate([r[k] for r in raw[a]])) for k in raw[a][0]}
            for a in ARMS
        }
        write_json(
            ep.REVIEW / "live.json",
            dict(
                rows=rows,
                timing_us=totals,
                source=sha(Path(__file__)),
                native=native,
                cpus=len(os.sched_getaffinity(0)),
                kernel=platform.release(),
                cases=CASES,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
