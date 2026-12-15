"""Blind command-delay identification on reconstructed 500 Hz G1 streams."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import anchor_lag_replay as replay
from tools.step_data import check, sha
from tools.servo_stress import require

ROOT = Path("runs/g1_foresight/capture")
REPORT = Path("review/g1-anchor/lag.json")
HEADER = Path("tools/anchor_rt/lag.hpp")
PROBE = Path("tools/anchor_lag.cpp")
FLAGS = [
    "-O3",
    "-DNDEBUG",
    "-std=c++20",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-ffp-contract=off",
    "-fPIC",
    "-shared",
]


@contextmanager
def native():
    with tempfile.TemporaryDirectory(prefix="anchor-probe-") as where:
        output = Path(where) / "lag.so"
        subprocess.run(["g++", *FLAGS, PROBE, "-o", output], check=True)
        lib = ctypes.CDLL(str(output))
        fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        lib.estimate.argtypes = [ctypes.c_int, fp, dp, dp]
        lib.estimate.restype = None

        def run(x, bus):
            require(
                x.ndim == 2 and x.shape[1] == 116 and len(x) > 0, "Invalid signal shape"
            )
            budget = np.ascontiguousarray(
                np.broadcast_to(bus, (len(x),)), dtype=np.float64
            )
            y = np.empty(len(x))
            lib.estimate(len(x), np.ascontiguousarray(x, dtype=np.float32), budget, y)
            require(np.all((y >= 0.0) & (y <= 20.0)), "Budget out of bounds")
            return y

        yield run


def impulses(x):
    u = x[:, 24:36].astype(float)
    velocity = x[:, 12:24].astype(float)
    delta = np.diff(u, axis=0, prepend=u[:1])
    accel = np.diff(velocity, axis=0, prepend=velocity[:1])
    jerk = np.diff(accel, axis=0, prepend=accel[:1])
    norm = np.linalg.norm(delta, axis=1)
    ticks = np.arange(len(x))
    use = np.flatnonzero((norm > 0.05) & (ticks < len(x) - 17) & (ticks > 15))
    idx = use[:, None] + 4 + np.arange(12)[None, :]
    require(np.allclose(x[idx, 111], 8.0), "Calibration sensor clock changed")
    y = (np.clip(jerk[idx], -2.0, 2.0) * delta[use, None, :]).sum(axis=-1) / norm[
        use, None
    ] ** 2
    return np.clip(y, -0.9, 0.9)


def calibrate():
    check(ROOT / "index.json", replay.CAPTURE)
    archive = json.loads((ROOT / "index.json").read_bytes())
    groups = defaultdict(list)
    names = []
    for r in archive["episodes"]:
        if (
            r["actor"] != "relay_s1"
            or r["profile"] == "clean"
            or r["group"] not in ("primary", "noise", "dynamic", "timed", "both")
        ):
            continue
        flags = r["flags"]
        for key, value in (
            ("--actuator-ms", "8"),
            ("--jitter-ms", "0"),
            ("--sensor-ms", "8"),
        ):
            require(flags[flags.index(key) + 1] == value, "Calibration profile changed")
        path = ROOT / r["features"]
        check(path, r["features_sha256"])
        x = np.fromfile(path, "<f4").reshape(r["ticks"], 116)
        groups[r["group"]].append(impulses(x))
        names.append(r["case"])
    all_y = np.concatenate([y for items in groups.values() for y in items])
    value = np.round(all_y.mean(axis=0), 4)
    # Verify that the final C++ coefficients reproduce the archived fit.
    template = HEADER.read_text().split("double base[]{")[1].split("};")[0]
    require(
        np.array_equal(np.array([float(s) for s in template.split(",")]), value),
        "Different response template",
    )
    summary = {}
    for key, items in groups.items():
        y = np.concatenate(items)
        summary[key] = dict(
            trials=len(items),
            n=len(y),
            mean=y.mean(axis=0).tolist(),
            std=y.std(axis=0).tolist(),
        )
    return dict(
        capture_sha256=replay.CAPTURE,
        summary_sha256=archive["summary_sha256"],
        actor="relay_s1",
        cases=names,
        n=len(all_y),
        template=value.tolist(),
        groups=summary,
    )


def read_columns(path, names):
    with path.open("rb") as source:
        headers = source.readline().decode().strip().split(",")
        data = np.loadtxt(
            source, delimiter=",", usecols=[headers.index(k) for k in names], ndmin=2
        )
    require(np.isfinite(data).all(), "Invalid telemetry")
    return dict(zip(names, data.T, strict=True))


def analyse(x, y, bus, data, diag):
    n = len(x)
    ids = np.arange(n)
    seq = data["policy_seq"]
    rx = data["applied_seq"]
    packet = data["packet_seq"]
    require(
        len(seq) == len(diag["trigger"]) == len(y) == n
        and np.all(seq >= 0)
        and np.all(rx >= 0)
        and np.all(np.diff(seq) >= 0)
        and np.all(np.diff(rx) >= 0)
        and np.all(np.diff(packet) >= 0)
        and np.all(packet <= ids + 1)
        and np.all(packet % 1 == 0)
        and np.array_equal(diag["tick"], ids)
        and np.array_equal(diag["seq"], seq)
        and np.allclose(x[:, 111] * 1000, data["sensor_age_us"], atol=0.01)
        and np.allclose(
            x[seq > 0, 115] * 1000, data["action_age_us"][seq > 0], atol=0.01
        ),
        "Sender clock mismatch",
    )
    active = (rx > 0) & (data["stop"] == 0)
    installed = active & (np.diff(packet, prepend=0) > 0)
    origin = packet.astype(int) - 1
    i = np.flatnonzero(active)
    require(
        np.all(origin[i] >= 0)
        and np.array_equal(rx[i], seq[origin[i]])
        and np.array_equal(data["send_age_us"][i], 2000 * (i - origin[i]))
        and np.array_equal(
            data["applied_age_us"][i],
            data["send_age_us"][i] + data["action_age_us"][origin[i]],
        ),
        "Receiver clock mismatch",
    )
    install = np.flatnonzero(installed)
    adopted = np.flatnonzero((seq > 0) & (np.diff(seq, prepend=0) > 0))
    # First actual uptake of each policy sequence. A newer packet may have
    # carried the same policy if the sending tick was superseded in transit.
    first = np.searchsorted(rx, seq[adopted])
    ok = (
        (first < n)
        & (rx[np.minimum(first, n - 1)] == seq[adopted])
        & active[np.minimum(first, n - 1)]
    )
    a, b = adopted[ok], first[ok]
    require(np.all(b >= a), "Negative uptake")
    plan = np.flatnonzero((diag["trigger"] >= 0) & (diag["skip"] == 0))
    require(np.all(diag["stage"][plan] == 1), "Unexpected plan start")
    # A plan timestamp predicts first reach or supersession of that sequence.
    # It does not assert that the first knot has nonzero amplitude.
    j = np.searchsorted(packet, plan + 1)
    got = (j < n) & active[np.minimum(j, n - 1)]
    p, q = plan[got], j[got]
    corrections = (diag["ff"] > 1e-6) | (diag["bias"] > 1e-6)
    corrected = install[corrections[origin[install]]]
    # During active plans the live controller holds the budget from plan
    # start. Score this schedule separately from a per-tick estimate.
    anchor = np.zeros(n, dtype=int)
    anchor[plan] = plan
    anchor = np.maximum.accumulate(anchor)
    require(
        np.all(diag["stage"][corrections] > 0)
        and np.isin(anchor[corrections], plan).all(),
        "Correction without a plan",
    )
    changed = np.flatnonzero(y > bus + 1e-6)
    info = dict(
        ticks=n,
        active_ticks=len(i),
        new_packets=len(install),
        repeated_ticks=len(i) - len(install),
        eligible_sent=int((seq > 0).sum()),
        policy_updates=len(adopted),
        policy_matched=len(a),
        exact_policy_packet=int((origin[b] == a).sum()),
        plan_starts=len(plan),
        plan_matched=len(p),
        correction_packets_sent=int(corrections.sum()),
        correction_packets_installed=len(corrected),
        adjusted_ticks=len(changed),
        first_adjustment_ms=2 * int(changed[0]) if len(changed) else None,
        max_budget_ms=float(y.max()),
        mean_budget_ms=float(y.mean()),
        estimated_sha256=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
        update_age_ms=(data["action_age_us"][a] * 0.001).tolist(),
    )

    def paired(start, end):
        return np.column_stack((2 * (end - start), np.full(len(start), bus), y[start]))

    settled = a >= 500
    locked = paired(origin[corrected], corrected)
    locked[:, 2] = y[anchor[origin[corrected]]]
    metrics = dict(
        policy=paired(a, b),
        policy_settled=paired(a[settled], b[settled]),
        policy_startup=paired(a[~settled], b[~settled]),
        packet=paired(origin[install], install),
        held_and_new=paired(origin[i], i),
        correction=paired(origin[corrected], corrected),
        correction_locked=locked,
        plan=paired(p, q),
    )
    return info, metrics


def stats(values):
    if not len(values):
        return dict(n=0)
    actual, fixed, estimate = values.T

    def score(pred):
        diff = pred - actual
        return dict(
            mean_ms=float(pred.mean()),
            mae_ms=float(abs(diff).mean()),
            rmse_ms=float(np.sqrt(np.mean(diff**2))),
            bias_ms=float(diff.mean()),
            p95_abs_ms=float(np.percentile(abs(diff), 95)),
            max_abs_ms=float(np.max(abs(diff))),
            within_2ms=int((abs(diff) <= 2.000001).sum()),
            under_by_over_2ms=int((diff < -2.000001).sum()),
        )

    delta = abs(estimate - actual) - abs(fixed - actual)
    return dict(
        n=len(values),
        actual_mean_ms=float(actual.mean()),
        actual_p95_ms=float(np.percentile(actual, 95)),
        actual_max_ms=float(actual.max()),
        fixed=score(fixed),
        estimate=score(estimate),
        lower=int((delta < -1e-6).sum()),
        higher=int((delta > 1e-6).sum()),
    )


def evaluate(temp):
    fit = calibrate()
    doc = json.loads((temp / "replay.json").read_bytes())
    require(
        doc["summary_sha256"] == replay.HISTORY
        and doc["hook_sha256"] == hashlib.sha256(replay.hook().encode()).hexdigest(),
        "Different hook",
    )
    check(replay.ev.ROOT / "summary.json", replay.HISTORY)
    check(replay.ev.ROOT / "matrix.json", doc["matrix_sha256"])
    plan = replay.ev.read(replay.ev.ROOT / "matrix.json")["protocol"]
    reference = {
        (r["actor"], r["case"]): r
        for r in replay.ev.read(replay.ev.ROOT / "summary.json")["episodes"]
    }
    expected = [
        ("track_" + s, label, c)
        for label, c in replay.cases(plan)
        for s in replay.ev.SEEDS
    ]
    groups = defaultdict(list)
    rows = []
    with native() as estimate:
        for row, (actor, label, c) in zip(doc["episodes"], expected, strict=True):
            require(
                actor == row["actor"]
                and label == row["link"]
                and all(row[k] == v for k, v in c.items()),
                "Unexpected case",
            )
            if row["original"]:
                require(
                    label not in replay.EXTRA
                    and all(
                        row[k] == v for k, v in reference[actor, row["case"]].items()
                    ),
                    "Replay changed",
                )
            else:
                require(label in replay.EXTRA, "Wrong stress arm")
            root = temp / label
            for key, d in replay.ev.HASHES.items():
                check(root / row[key], row[d])
            f = root / (row["diag"] + ".f32")
            check(f, row["features_sha256"])
            x = np.fromfile(f, "<f4").reshape(row["ticks"], 116)
            bus = row["budget_ms"]
            # Predictions precede decoding all receiver-side and queue labels.
            y = estimate(x, bus)
            require(np.array_equal(y, estimate(x, bus)), "Non-reproducible predictions")
            halfway = len(x) // 2
            require(
                np.array_equal(y[:halfway], estimate(x[:halfway], bus)),
                "Future contraction",
            )
            require(
                np.all((y >= bus) & (y <= min(bus + 6.0, 20.0)))
                and (bus or not y.any()),
                "Budget limit",
            )
            data = read_columns(
                root / row["csv"],
                "policy_seq applied_seq packet_seq stop sensor_age_us action_age_us send_age_us applied_age_us".split(),
            )
            diag = read_columns(
                root / row["diag"], "tick seq trigger skip stage bias ff".split()
            )
            info, metrics = analyse(x, y, bus, data, diag)
            age = info.pop("update_age_ms")
            trial = dict(
                actor=actor,
                case=c["case"],
                link=label,
                original=row["original"],
                features_sha256=row["features_sha256"],
                csv_sha256=row["csv_sha256"],
                diag_sha256=row["diag_sha256"],
                **info,
                policy=stats(metrics["policy"]),
                plan=stats(metrics["plan"]),
            )
            rows.append(trial)
            for k in (label, "archive" if row["original"] else "stress"):
                groups[k].append((trial, metrics, age))
    summary = {}
    for key, group in groups.items():
        ages = np.concatenate([np.asarray(a) for _, _, a in group])
        agg = {
            k: sum(r[k] for r, _, _ in group)
            for k in info
            if k.endswith(
                (
                    "_ticks",
                    "_starts",
                    "_matched",
                    "_packets",
                    "_sent",
                    "_updates",
                    "_installed",
                )
            )
            or k in ("ticks", "exact_policy_packet")
        }
        start = [
            r["first_adjustment_ms"]
            for r, _, _ in group
            if r["first_adjustment_ms"] is not None
        ]
        summary[key] = dict(
            episodes=len(group),
            adjusted_episodes=len(start),
            first_adjustment_median_ms=float(np.median(start)) if start else None,
            source_age_mean_ms=float(ages.mean()),
            source_age_p95_ms=float(np.percentile(ages, 95)),
            **agg,
            **{k: stats(np.concatenate([m[k] for _, m, _ in group])) for k in metrics},
        )
    sources = [
        HEADER,
        PROBE,
        "tools/anchor_lag.py",
        "tools/anchor_lag_replay.py",
        "tools/foresight_rt/signals.hpp",
        "tools/foresight_rt/capture.cmake",
        "tools/reach_rt/CMakeLists.txt",
        "tools/eval_span.py",
        "cpp_deploy/include/command_transport.hpp",
    ]
    return dict(
        header_sha256=sha(HEADER),
        source_sha256=sha(Path(__file__)),
        summary_sha256=replay.HISTORY,
        matrix_sha256=doc["matrix_sha256"],
        hook_sha256=doc["hook_sha256"],
        sources={Path(p).as_posix(): sha(Path(p)) for p in sources},
        compiler=subprocess.check_output(
            ["g++", "-dumpfullversion"], text=True
        ).strip(),
        flags=FLAGS,
        calibration=fit,
        replay_matches=60,
        stress_links=replay.EXTRA,
        summary=summary,
        rows=rows,
        method="Calibrated on historical Cadence relay_s1 8 ms transport. For each 500 Hz packet, use only the known budget and a 116-float sender vector. Velocity second differences are aligned to past target updates at their actual dispatch times. No packet receipts, rollouts, or true actuator state are available online.",
        validation="Track on 60 historical Reach gaps, exact physical CSV, pose, sender diagnostics and actuator report hashes. Another 30 trials only change transport parameters in the dynamic plus inference queue cases. Offline shadow estimates never affect the saved commands or poses. Duplicate and half-prefix predictions are required to match exactly.",
        metrics="All errors in ms, pooled by event. Policy uses first adoption of a policy sequence to its first uptake, including supersession by a later packet with the same action. Startup ends at 1 s. Packet and correction use exact first installations of distinct sender packets. Held_and_new counts all active receiver ticks, including repeated packets. Plan uses first receipt reaching or passing the plan-start sequence. Corrections are outgoing post-projection bias or feedforward above 1e-6. Correction_locked freezes the estimate at the original Track plan start. Lower/higher count changes in absolute error at 1e-6 tolerance. Within 2 ms includes ties. Source age is a separate pipeline clock.",
        limits="Policy timing targets transport onset, not motor settling. Queue-only delays are not added to the bus. Receiver labels exist only for retrospective scoring. Unobserved future jitter, clipping, contact accelerations and missing excitation can defeat the estimate. At most 6 ms beyond the declared budget, no downward adjustment. All results are simulation-only.",
    )


def main():
    with tempfile.TemporaryDirectory(prefix="anchor-lag-") as where:
        root = Path(where)
        replay.collect(root)
        report = evaluate(root)
    save(report)


def save(report):
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    for name, g in report["summary"].items():
        s = g["policy"]
        print(
            name,
            s["n"],
            round(s["actual_mean_ms"], 3),
            round(s["fixed"]["mae_ms"], 3),
            round(s["estimate"]["mae_ms"], 3),
            g["adjusted_episodes"],
        )


if __name__ == "__main__":
    main()
