"""Compare pre-registered lead against two target extrapolators on a delayed local-PD bench."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from tools import foresight_drive as fd

SOURCE = Path(__file__).with_suffix(".cpp")
REPORT = fd.REPORT.with_name("ack.json")
PROFILES = ("fixed8", "jitter", "step")
MODES = ("zero", "delayed", "lead", "fixed", "ack")


def delays(n, kind):
    # Integer 2 ms ticks. Matched link sequence across all trajectories of equal length.
    if kind == "fixed8":
        return np.full(n, 4, int)
    if kind == "jitter":
        return np.random.default_rng(141287).integers(4, 9, n)
    if kind == "step":
        return np.where((np.arange(n) >= n // 3) & (np.arange(n) < 2 * n // 3), 8, 2)
    raise ValueError("Unknown link")


def schedule(latency):
    """Keep only the newest installed command. ACKs represent actual installations."""
    n = len(latency)
    fd.check(
        n > 0
        and latency.dtype.kind in "iu"
        and np.all((latency >= 0) & (latency <= 10)),
        "Invalid transport trace",
    )
    ids = np.arange(n)
    arrival = ids + latency
    installs = np.full(n, -1, int)
    valid = arrival < n
    np.maximum.at(installs, arrival[valid], ids[valid])
    installs = np.maximum.accumulate(installs)
    changed = installs > np.r_[-1, installs[:-1]]
    estimate = np.zeros(n)
    mean = 8.0
    for i in range(n):
        j = i - 3
        if j >= 0 and changed[j]:
            mean = 0.75 * mean + 0.25 * 2 * (j - installs[j])
        estimate[i] = mean
    return installs, estimate


def targets():
    fd.check(fd.digest(fd.CADENCE / "summary.json") == fd.HISTORY, "Wrong history")
    index = json.loads(fd.INDEX.read_bytes())
    fd.check(index["summary_sha256"] == fd.HISTORY, "Wrong capture")
    signals = {}
    for row in index["episodes"]:
        if not row["actor"].startswith("relay_") or fd.partition(row) != "holdout":
            continue
        path = fd.CAPTURE / row["features"]
        fd.check(fd.digest(path) == row["features_sha256"], "Input changed")
        a = np.fromfile(path, dtype="<f4").reshape(row["ticks"], 116)
        for j, name in ((27, "left"), (33, "right")):
            signals[row["actor"] + "/" + row["case"] + "/" + name] = a[:, j].copy()
    fd.check(len(signals) == 44, "Expected 22 held-out two-leg profiles")
    for hz in (2, 4):
        t = np.arange(2500) // 10 * 0.020
        signals[str(hz) + "hz"] = (0.08 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return signals


def native(payload, wsl):
    prefix = ["wsl.exe", "-d", "Ubuntu", "-u", "zhu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=SOURCE.parent) as tmp:
        exe = "./" + Path(tmp).name + "/probe"
        subprocess.run(
            prefix
            + [
                "g++",
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-ffp-contract=off",
                "-I../cpp_deploy/include",
                SOURCE.name,
                "-o",
                exe,
            ],
            cwd=SOURCE.parent,
            check=True,
            timeout=90,
        )
        proc = subprocess.run(
            prefix + [exe],
            cwd=SOURCE.parent,
            check=True,
            timeout=120,
            input=payload.encode("ascii"),
            stdout=subprocess.PIPE,
        )
    return np.loadtxt(io.BytesIO(proc.stdout))


def summarize(rows):
    n = sum(v["n"] for v in rows)
    summaries = {}
    for mode in MODES:

        def total(k):
            return sum(v[mode][k] for v in rows)

        ref = np.array([v["delayed"]["reference_sse"] for v in rows])
        delta = np.array([v[mode]["reference_sse"] for v in rows]) - ref
        summaries[mode] = dict(
            reference_rmse_mrad=1000 * (total("reference_sse") / n) ** 0.5,
            target_rmse_mrad=1000 * (total("target_sse") / n) ** 0.5,
            pd_clips=total("pd_clips"),
            motor_clips=total("motor_clips"),
            cap_ticks=total("cap_ticks"),
            active_ticks=total("active_ticks"),
            peak_mrad=max(r[mode]["peak_mrad"] for r in rows),
            better=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
        )
    return dict(traces=len(rows), ticks=n, **summaries)


def run(traces, wsl=False):
    payload = io.StringIO()
    ordering = []
    for category in PROFILES:
        for label, series in traces.items():
            n = len(series)
            lag = delays(n, category)
            installed, estimate = schedule(lag)
            print(n, file=payload)
            np.savetxt(
                payload,
                np.column_stack((series, installed, estimate)),
                fmt="%.10g %d %.10g",
            )
            ordering.append((category, label, n, lag, installed, estimate))
    out = native(payload.getvalue(), wsl)
    fd.check(
        out.shape == (len(ordering) * len(MODES), 7) and np.isfinite(out).all(),
        "Bad native trace",
    )
    rows = defaultdict(list)
    for (category, label, n, lag, installed, estimate), group in zip(
        ordering, out.reshape(-1, len(MODES), 7), strict=True
    ):
        row = dict(
            trace=label,
            n=n,
            forecast_mae_ms=float(np.mean(abs(estimate - 2 * lag))),
            fixed_mae_ms=float(np.mean(abs(8 - 2 * lag))),
            installations=int((installed > np.r_[-1, installed[:-1]]).sum()),
        )
        for mode, z in zip(MODES, group, strict=True):
            row[mode] = dict(
                reference_sse=float(z[0]),
                target_sse=float(z[1]),
                pd_clips=int(z[2]),
                motor_clips=int(z[3]),
                active_ticks=int(z[4]),
                cap_ticks=int(z[5]),
                peak_mrad=float(1000 * z[6]),
            )
        fd.check(
            row["zero"]["reference_sse"] == 0
            and not row["delayed"]["active_ticks"]
            and all(row[m]["peak_mrad"] <= 6.0001 for m in MODES),
            "Failed bounds",
        )
        if category == "fixed8":
            fd.check(row["fixed"] == row["ack"], "Mismatched constant estimate")
        rows[category].append(row)
    return rows


def study(wsl=False):
    traces = targets()
    measurements = run(traces, wsl)
    summary = {}
    for key, rows in measurements.items():
        real = [v for v in rows if "/" in v["trace"]]
        summary[key] = dict(
            heldout=summarize(real),
            **{v["trace"]: summarize([v]) for v in rows if "/" not in v["trace"]},
        )
        for col in ("fixed_mae_ms", "forecast_mae_ms"):
            summary[key]["heldout"][col] = sum(r[col] * r["n"] for r in real) / sum(
                r["n"] for r in real
            )
    return dict(
        scope="Post hoc isolated SIL. Historical Relay nominal knee targets only, never measured hardware or changed controller outcomes. "
        "22 episodes, left and right replayed separately with identical normalized knee plant. Includes holdout stairs and clean. "
        "Synthetic 0.08 rad 2/4 Hz held at 50 Hz. No future target or ACK preview.",
        protocol="Sample interval 2 ms, input controls current nominal q_des, all runs begin at first target, zero velocity. "
        "Single axis J=.085 kg m^2, Kp=99.09842777666111, Kd=6.308801853496639, 20 Nm bench cap. "
        "Cadence Dynamic, 4 ms motor pole. Zero reference removes target transport only. "
        "Delayed and Lead use the same link. Lead runs with constant permission, local 8 ms sensor age and 8 ms bus estimate. "
        "Fixed and ACK apply clamp((target[k]-target[k-10])*budget_ms/20,+/-6 mrad), slew <=1.5 mrad/tick before "
        "same measured and extrapolated PD headroom taper. No event residual, terrain gate or external load. "
        "Fixed budget 8 ms. ACK updates 3 ticks after actual installation, EWMA alpha=.25, initial 8 ms, newest packet wins. "
        "Latency schedules: fixed 8 ms, uniform 8 to 16 ms in 2 ms increments seeded 141287, 4/16/4 ms in thirds. "
        "Estimator MAE compares pre-send estimates to scheduled delay including superseded packets. "
        "RMSE across post-step positions against paired zero-transport position or the current raw policy target. "
        "Clip counts are PD and dynamic motor joint-ticks. Cap counts include applied offsets >=5.999 mrad. "
        "Better and worse count individual traces relative to uncompensated delayed reference error.",
        summary_sha256=fd.HISTORY,
        capture_sha256=fd.digest(fd.INDEX),
        source_sha256=fd.digest(Path(__file__)),
        probe_sha256=fd.digest(SOURCE),
        header_sha256=fd.digest(fd.HEADER),
        weights_sha256=fd.digest(fd.WEIGHTS),
        dynamic_sha256=fd.digest(fd.ROOT / "tools/cadence_rt/dynamic.hpp"),
        summary=summary,
        rows=measurements,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wsl", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    args = p.parse_args()
    data = study(args.wsl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    for k, v in data["summary"].items():
        q = v["heldout"]
        print(k, q["fixed_mae_ms"], q["forecast_mae_ms"])
        for m in MODES:
            print(
                m,
                *[
                    round(q[m][f], 5)
                    for f in (
                        "reference_rmse_mrad",
                        "target_rmse_mrad",
                        "pd_clips",
                        "motor_clips",
                        "cap_ticks",
                        "better",
                        "worse",
                    )
                ],
            )
