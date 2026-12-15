"""Fit the Foresight event-local joint displacement residual and qualify the lead filter."""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CADENCE = ROOT / "runs/g1_cadence/eval"
CAPTURE = ROOT / "runs/g1_foresight/capture"
INDEX = CAPTURE / "index.json"
HISTORY = "b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee"
REPORT = ROOT / "review/g1-foresight/drive.json"
HEADER = ROOT / "tools/foresight_rt/lead.hpp"
WEIGHTS = HEADER.with_name("residual_weights.hpp")
PROBE = ROOT / "tools/foresight_drive_probe.cpp"
AXES = np.array([0, 3, 4])
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def partition(r):
    if r.get("width_mm") == 217:
        return "calibrate"
    if r.get("width_mm") in (261, 255) or r["scene"] == "stairs":
        return "holdout"
    return "train"


def features(x):
    """x contains three sagittal angles, velocities, and nominal targets."""
    e = np.clip(2 * (x[:, 6:9] - x[:, :3]), -2.0, 2.0)
    v = np.clip(0.125 * x[:, 3:6], -2.0, 2.0)
    return np.stack(
        [
            np.column_stack(
                [
                    e,
                    v,
                    e[:, j] * np.abs(e[:, j]),
                    v[:, j] * np.abs(v[:, j]),
                    e[:, j] * np.abs(v[:, j]),
                ]
            )
            for j in range(3)
        ]
    )


def predict(x, weights):
    return np.clip(np.einsum("anf,af->na", features(x), weights), -0.09, 0.09)


def windows(full, walls):
    """Pool overlapping physical event windows once per foot and tick."""
    n = len(full)
    check(
        full.shape == (n, 116) and walls.shape == (n, 2) and np.isfinite(full).all(),
        "Corrupt features",
    )
    for foot in (0, 1):
        contacts = np.flatnonzero(walls[:, foot]) + 1
        if not contacts.size:
            continue
        starts = contacts[np.r_[True, np.diff(contacts) > 20]]
        keep = np.zeros(n, bool)
        for t in starts:
            keep[max(0, t - 20) : t + 41] = True
        # Label at k+8 is the sensor reading at k+16 ms, conditional on
        # identical 8 ms sensor delays at both endpoints. Only k is an input.
        t = np.flatnonzero(
            keep[:-8]
            & (full[:-8, 112] == 1)
            & (full[:-8, 111] == 8)
            & (full[8:, 111] == 8)
            & (full[:-8, 115] >= 0)
            & (full[:-8, 115] < 52)
        )
        if not len(t):
            continue
        j = foot * 6 + AXES
        x = full[t][:, np.r_[j, 12 + j, 24 + j]].astype(np.float64)
        y = full[t + 8][:, j].astype(np.float64) - x[:, :3] - 0.016 * x[:, 3:6]
        yield x, y


def data():
    check(digest(CADENCE / "summary.json") == HISTORY, "Cadence changed")
    prior = json.loads((CADENCE / "summary.json").read_bytes())
    ref = {
        (r["actor"], r["case"]): r
        for r in prior["episodes"]
        if r["actor"][:-3] in ("pivot", "relay", "cadence")
    }
    record = json.loads(INDEX.read_bytes())
    check(
        record["summary_sha256"] == HISTORY
        and len(ref) == len(record["episodes"]) == 246,
        "Capture mismatch",
    )
    split = {g: [] for g in ("train", "calibrate", "holdout")}
    members = {g: set() for g in split}
    counts = {g: 0 for g in split}
    for r in record["episodes"]:
        original = ref.pop((r["actor"], r["case"]))
        check(all(r[k] == v for k, v in original.items()), "Capture identity mismatch")
        cat = partition(r)
        members[cat].add(r["course"])
        if r["profile"] != "combined" or r["scene"] != "gap":
            continue
        src = CAPTURE / r["features"]
        csv = CADENCE / r["csv"]
        check(
            digest(src) == r["features_sha256"] and digest(csv) == r["csv_sha256"],
            "Data changed",
        )
        full = np.fromfile(src, dtype="<f4").reshape(r["ticks"], 116)
        with csv.open("rb") as stream:
            names = stream.readline().decode().strip().split(",")
            wall = (
                np.loadtxt(
                    stream,
                    delimiter=",",
                    usecols=[names.index(k) for k in ("left_wall", "right_wall")],
                    ndmin=2,
                )
                > 0
            )
        samples = list(windows(full, wall))
        counts[cat] += int(bool(samples))
        split[cat].extend(samples)
    check(
        not ref
        and sum(map(len, members.values())) == len(set.union(*members.values())),
        "Route leakage",
    )
    return {
        g: tuple(np.vstack(z) for z in zip(*samples, strict=True))
        for g, samples in split.items()
    }, dict(
        assigned_courses={k: sorted(v) for k, v in members.items()},
        contributing_episodes=counts,
    )


def fit(x, y, penalty):
    f = features(x)
    return np.round(
        np.stack(
            [
                np.linalg.solve(a.T @ a + penalty * np.eye(9), a.T @ y[:, j])
                for j, a in enumerate(f)
            ]
        ),
        10,
    )


def metrics(y, est):
    err = 1000 * (y - est)
    return dict(
        rmse_mrad=float(np.sqrt(np.mean(err**2))),
        by_axis_rmse_mrad=np.sqrt(np.mean(err**2, axis=0)).tolist(),
        p95_abs_mrad=float(np.percentile(np.abs(err), 95)),
    )


def train(sets):
    candidates = []
    xc, yc = sets["calibrate"]
    for penalty in PENALTIES:
        weight = fit(*sets["train"], penalty)
        score = metrics(yc, predict(xc, weight))["rmse_mrad"]
        candidates.append(dict(penalty=penalty, rmse_mrad=score))
    chosen = min(candidates, key=lambda e: e["rmse_mrad"])["penalty"]
    weights = fit(*sets["train"], chosen)
    results = {}
    for split, (x, y) in sets.items():
        results[split] = dict(
            foot_ticks=len(x),
            constant_velocity=metrics(y, 0.0),
            hybrid=metrics(y, predict(x, weights)),
        )
    return weights, dict(selection=candidates, penalty=chosen, errors=results)


def export(weights):
    rows = ",\n".join(
        "    {" + ", ".join(f"{w:.10f}" for w in row) + "}" for row in weights
    )
    return (
        "#pragma once\n// Fitted by tools/foresight_drive.py on historical Cadence trajectories.\n"
        "namespace foresight::correction {\ninline constexpr double weights[3][9]{\n"
        + rows
        + "\n};\n} // namespace foresight::correction\n"
    ).encode()


def reproduce():
    sets, splits = data()
    weights, training = train(sets)
    payload = export(weights)
    if WEIGHTS.exists():
        check(WEIGHTS.read_bytes() == payload, "Different residual coefficients")
    else:
        WEIGHTS.write_bytes(payload)
    print(json.dumps(training, indent=2), flush=True)
    return sets, weights, dict(**training, **splits)


CASES = {
    # period ticks, sensor ticks, actuation ticks, estimated transport ms,
    # use Cadence dynamic actuator, inject 20 ms torque pulse every 500 ms
    "zero_2hz": (250, 0, 0, 0, 0, 0),
    "nominal_2hz": (250, 4, 4, 8, 0, 0),
    "dynamic_2hz": (250, 4, 4, 8, 1, 0),
    "dynamic_4hz": (125, 4, 4, 8, 1, 0),
    "underestimate_2hz": (250, 4, 6, 8, 1, 0),
    "overestimate_2hz": (250, 4, 2, 8, 1, 0),
    "disturbed_2hz": (250, 4, 4, 8, 1, 1),
}
MODES = ("base", "lead", "residual")


def evaluate(z, period):
    # Last four seconds after the first second transient.
    t = np.arange(500, 2500)
    ss = z[t]
    ref, q, tau, motor, lead, residual, _ = ss.T
    phase = np.exp(-2j * np.pi * t / period)
    gain = np.dot(q, phase) / np.dot(ref, phase)
    error = q - ref
    return dict(
        lag_ms=float(-np.angle(gain) * period / np.pi),
        gain=float(abs(gain)),
        tracking_rmse_mrad=float(1000 * np.sqrt(np.mean(error**2))),
        peak_abs_error_mrad=float(1000 * np.max(np.abs(error))),
        pulse_window_rmse_mrad=float(
            1000 * np.sqrt(np.mean(error[(t % 250 >= 90) & (t % 250 < 140)] ** 2))
        ),
        pd_clipped=int((np.abs(tau) > 20.0).sum()),
        drive_clipped=int(z[-1, 6] - z[499, 6]),
        peak_motor_nm=float(np.max(np.abs(motor))),
        peak_lead_mrad=float(1000 * np.max(np.abs(lead))),
        peak_residual_mrad=float(1000 * np.max(np.abs(residual))),
        lead_ticks=int(np.count_nonzero(lead)),
        residual_ticks=int(np.count_nonzero(residual)),
    )


def native(x, weights, wsl=False):
    prefix = ["wsl.exe", "-d", "Ubuntu", "-u", "zhu", "--exec"] if wsl else []
    payload = io.StringIO()
    print(len(x), file=payload)
    np.savetxt(payload, x, fmt="%.10g")
    for case in CASES.values():
        for m in range(len(MODES)):
            print(*case, m, file=payload)
    with tempfile.TemporaryDirectory(dir=PROBE.parent) as tmp:
        exe = "./" + Path(tmp).name + "/foresight_drive_probe"
        subprocess.run(
            prefix
            + [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-ffp-contract=off",
                "-O3",
                "-I../cpp_deploy/include",
                PROBE.name,
                "-o",
                exe,
            ],
            cwd=PROBE.parent,
            timeout=90,
            check=True,
        )
        run = subprocess.run(
            prefix + [exe],
            cwd=PROBE.parent,
            timeout=90,
            check=True,
            input=payload.getvalue().encode("ascii"),
            stdout=subprocess.PIPE,
        )
    output = np.fromstring(run.stdout, sep=" ")
    check(
        len(output) == len(x) * 3 + len(CASES) * len(MODES) * 2500 * 7
        and np.isfinite(output).all(),
        "Bad probe output",
    )
    y = output[: len(x) * 3].reshape(-1, 3)
    maxerr = float(np.max(np.abs(y - predict(x, weights))))
    check(maxerr < 1e-12, "Native residual differs")
    blocks = output[len(x) * 3 :].reshape(len(CASES), len(MODES), 2500, 7)
    check(
        np.array_equal(blocks[0, 0], blocks[0, 1])
        and np.array_equal(blocks[0, 1], blocks[0, 2]),
        "Zero delay changed",
    )
    stats = {}
    for (k, case), block in zip(CASES.items(), blocks, strict=True):
        if not case[-1]:
            check(np.array_equal(block[1], block[2]), "Non-event residual")
        stats[k] = {m: evaluate(z, case[0]) for m, z in zip(MODES, block, strict=True)}
    return dict(
        rows=len(x),
        max_abs_error_rad=maxerr,
        zero_delay_exact=True,
        no_event_exact=True,
        boundary_checks=True,
    ), stats


def study(wsl=False):
    sets, weights, training = reproduce()
    parity, fixture = native(np.vstack([x for x, y in sets.values()]), weights, wsl)
    return dict(
        protocol="Retrospective Cadence SIL. Target is measured joint position at tick k+8 minus q(k) + 0.016*dq(k) baseline, "
        "with a constant sensor age of 8 ms across endpoints. Only the current observation and raw target are inputs. "
        "Same-foot wall onsets from integration k-1 first visible at k. Merge at gaps <=40 ms. "
        "Use the union of [-40,+80] ms windows relative to first contact for training and offline regression metrics. "
        "These are label-selected samples, not detections. Include only enabled non-stale combined gap traces. "
        "Share coefficients across left/right by axis, no intercept. Minimum overall calibration RMSE selects ridge penalty. "
        "Use all samples from each selected route, never random foot-frame splits. Exclude non-gap and clean profiles.",
        scope="Software bench, no device identification. Foresight runtime uses a 20 ms target difference and a fraction of "
        "forecast displacement, not the full predicted joint offset. Feed the residual only on a predicted event for 72 ms "
        "and only at combined ages 12-20 ms. No timing lead or residual for zero delay. "
        "Static PD headroom checks do not constrain unknown future contact loads.",
        axes=["hip_pitch", "knee", "ankle_pitch"],
        training=training,
        weights=weights.tolist(),
        cap_rad=dict(lead=0.006, residual=0.003, forecast=0.09),
        parity=parity,
        fixture_protocol="One sagittal joint, local PD with Cadence dynamic or nominal drive. 500 Hz semi-implicit integration, "
        "J=0.085 kg m^2, 20 Nm fixture limit, tau=4 ms, kp=99.09842777666111, kd=6.308801853496639. "
        "Reference 0.080 rad sine sampled at 50 Hz. Last 4 s of 5 s, 2000 points, phase from fundamental DFT "
        "including 20 ms hold, transport, actuator and plant. Gate marker 30 ms before each synthetic -24 Nm "
        "pulse lasting 20 ms every 500 ms in disturbed case only. No predictor evaluation or PD stress exterior here. "
        "Pulse metric is first 100 ms from equivalent phase. Zero case has no transport, motor lag retained. "
        "Case values ordered period ticks, sensor ticks, transport ticks, assumed actuator ms, dynamic flag, pulse flag.",
        cases=CASES,
        fixture=fixture,
        summary_sha256=HISTORY,
        capture_sha256=digest(INDEX),
        source_sha256=digest(Path(__file__)),
        header_sha256=digest(HEADER),
        weights_sha256=digest(WEIGHTS),
        probe_sha256=digest(PROBE),
        dynamic_sha256=digest(ROOT / "tools/cadence_rt/dynamic.hpp"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wsl", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    opts = p.parse_args()
    result = study(opts.wsl)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    opts.out.write_bytes(
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    )
    print(result["parity"])
    for name, r in result["fixture"].items():
        print(
            name,
            [
                [
                    round(v[k], 5)
                    for k in (
                        "lag_ms",
                        "gain",
                        "tracking_rmse_mrad",
                        "peak_residual_mrad",
                    )
                ]
                for v in r.values()
            ],
        )
