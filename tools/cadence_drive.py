"""Validate the optional Cadence drive against independent 500 Hz excitation and nominal controls."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "review/g1-servo-identifiability.json"
SOURCE_SHA = "b1e09f7c13b604a45dc6c3904ad7f4d3a5196bede30584d24e8face1da2a0a6b"
PROBE = ROOT / "tools/cadence_drive_probe.cpp"
HEADER = ROOT / "tools/cadence_rt/dynamic.hpp"
REPORT = ROOT / "review/g1-cadence/drive.json"
JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
DT = 0.002
ALPHA = 1 - math.exp(-DT / 0.004)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def anchors():
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Historical A fit changed")
    doc = json.loads(SOURCE.read_bytes())
    joints = [doc["joints"]["right_" + key]["full"]["coefficients"] for key in JOINTS]
    result = {}
    for name, exponent in (("friction_rad", 0.5), ("bandwidth_hz", -0.5)):
        values = [r[name] for r in joints]
        center = statistics.median(values)
        result[name] = dict(
            values=values,
            median=center,
            weights=[
                round(min(1.35, max(0.65, (v / center) ** exponent)), 6) for v in values
            ],
        )
    return result


def reference(rows, dynamic, weights):
    """Calculate in equivalent normalized coordinates and recover torque at the output."""
    output = []
    memory = np.zeros((29, 3))
    a, b = math.exp(-DT / 0.35), math.exp(-DT / 2)
    for j, request, v, limit, alpha in rows:
        previous, fast, slow = memory[j]
        if not dynamic:
            tau = alpha * request + (1 - alpha) * previous
            memory[j, 0] = tau
            output.append((tau, 0, 0, 1, 1, 1, alpha, tau, 0))
            continue
        before = 0.7 * fast + 0.3 * slow
        stress = min(1, max(0, (before - 0.04) / 0.16))
        ratio = request / limit
        loss_factor = weights["friction_rad"]["weights"][j % 6] if j < 12 else 1
        pole_factor = weights["bandwidth_hz"]["weights"][j % 6] if j < 12 else 1
        loss = 0.0
        if ratio * v > 0:
            loss = (
                0.03
                * loss_factor
                * abs(ratio)
                * (0.4 + 0.6 * abs(ratio))
                * math.tanh(abs(v) / 0.4)
            )
        target = ratio - math.copysign(loss, ratio)
        bw = (
            1 / (1 + pole_factor * (0.28 * abs(ratio) + 0.2 * stress))
            if alpha < 1
            else 1
        )
        weight = 1 - (1 - alpha) ** bw
        filtered = (previous / limit) * (1 - weight) + target * weight
        speed = 1 - 0.35 * min(1, max(0, (abs(v) - 4) / 12)) if filtered * v > 0 else 1
        temperature = 1 - 0.25 * stress
        out = math.copysign(min(abs(filtered), speed, temperature), filtered)
        fast = a * fast + (1 - a) * out**2
        slow = b * slow + (1 - b) * fast
        memory[j] = (out * limit, fast, slow)
        output.append(
            (
                out * limit,
                limit * loss,
                before,
                temperature,
                speed,
                bw,
                weight,
                filtered * limit,
                0.7 * fast + 0.3 * slow,
            )
        )
    return np.array(output)


def excitation():
    # The 100 Nm normalizer is a test fixture. The closed loop uses per-joint limits.
    def step(request, v=0, width=50, j=3, alpha=ALPHA):
        return [(j, request, v, 100.0, alpha)] * width

    cases = {
        "low_step": step(15),
        "high_step": step(95),
        "heat_cool": step(100, width=3500) + step(0, width=5000) + step(100, width=1),
        "motoring": step(100, 16, 1, alpha=1),
        "braking": step(-100, 16, 1, alpha=1),
        "reversal": step(100, width=20) + step(-100, 16, 1, alpha=0.02),
        "isolation": step(100, width=500) + step(100, width=1, j=9),
        "sweep": [
            (0, 70 * math.sin(2 * math.pi * k * DT * 12), 0.0, 100.0, ALPHA)
            for k in range(1000)
        ],
    }
    rng = np.random.default_rng(22013)
    cases["all_axes"] = [
        (
            j,
            float(rng.uniform(-1, 1)) * limit,
            float(rng.uniform(-20, 20)),
            limit,
            float(rng.choice([1.0, 0.02, ALPHA, 0.8])),
        )
        for _ in range(128)
        for j in range(29)
        for limit in (15.0 + 3 * j,)
    ]
    cases["repeat"] = cases["high_step"]
    return cases


def native(cases, wsl):
    payload = []
    for name in ("nominal", "dynamic"):
        for rows in cases.values():
            payload.append(f"{name} {len(rows)}\n")
            payload.extend(" ".join(map(str, row)) + "\n" for row in rows)
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=ROOT / "tools") as tmp:
        exe = "./" + Path(tmp).name + "/probe"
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
            check=True,
            timeout=90,
            cwd=PROBE.parent,
        )
        result = subprocess.run(
            prefix + [exe],
            check=True,
            input="".join(payload).encode("ascii"),
            stdout=subprocess.PIPE,
            cwd=PROBE.parent,
            timeout=90,
        )
    lines = iter(result.stdout.splitlines())
    tables = {}
    for name in ("nominal", "dynamic"):
        for k, rows in cases.items():
            values = np.fromstring(
                b" ".join(next(lines) for _ in rows), sep=" "
            ).reshape(len(rows), 9)
            report = json.loads(next(lines))
            if (
                not np.isfinite(values).all()
                or report["joint_ticks"] != len(rows)
                or report["profile"] != name
                or report["invalid_inputs"] != 0
            ):
                raise ValueError("Bad probe trace")
            tables[name, k] = (values, report)
    if next(lines, None) is not None:
        raise ValueError("Trailing probe output")
    return tables


def validate(cases, tables, weights):
    largest = 0.0
    for (mode, case), (values, stats) in tables.items():
        rows = cases[case]
        ref = reference(rows, mode == "dynamic", weights)
        np.testing.assert_allclose(values, ref, atol=1e-10, rtol=0)
        largest = max(largest, float(np.max(abs(values - ref))))
        limits = np.array([r[3] for r in rows])
        v = np.array([r[2] for r in rows])
        np.testing.assert_allclose(
            stats["loss_proxy_j"], np.dot(values[:, 1], abs(v)) * DT, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            stats["peak_output_ratio"],
            max(abs(values[:, 0]) / limits),
            atol=1e-12,
            rtol=0,
        )
        counts = dict(
            thermal_active=values[:, 3] < 1,
            friction_active=values[:, 1] > 1e-9,
            thermal_clipped=abs(values[:, 7]) > limits * values[:, 3],
            speed_clipped=abs(values[:, 7]) > limits * values[:, 4],
        )
        counts["dynamic_clipped"] = counts["thermal_clipped"] | counts["speed_clipped"]
        if any(stats[k] != int(mask.sum()) for k, mask in counts.items()):
            raise ValueError("Incorrect clipping accounting")

    def trace(k, mode="dynamic"):
        return tables[mode, k][0]

    def t90(k, target, mode):
        x = np.flatnonzero(trace(k, mode)[:, 0] >= target * 0.90)
        return (int(x[0]) + 1) * 2

    def gain(mode):
        # Last 1 s contains an integer number of 12 Hz cycles.
        y = trace("sweep", mode)[-500:, 0]
        return float(abs(np.fft.rfft(y)[12]) / 250 / 70)

    np.testing.assert_array_equal(trace("high_step"), trace("repeat"))
    np.testing.assert_array_equal(trace("isolation")[-1], trace("heat_cool")[0])
    hot = trace("heat_cool")
    if not (
        trace("motoring")[0, 0] == 65
        and trace("braking")[0, 0] == -100
        and trace("braking")[0, 1] == 0
        and trace("reversal")[-1, 0] == 65
        and trace("reversal")[-1, 1] == 0
        and hot[3499, 0] == 75
        and hot[-1, 3] == 1
        and hot[-1, 2] < 0.04
    ):
        raise ValueError("Wrong thermal, speed or signed loss behavior")
    return dict(
        max_abs_error=largest,
        nominal_bit_exact=True,
        invalid_inputs_rejected=5,
        isolation_exact=True,
        reset_exact=True,
        heat_cool=dict(
            first_thermal_cap_ms=2 * (1 + int(np.flatnonzero(hot[:, 3] < 1)[0])),
            torque_after_7s_nm=float(hot[3499, 0]),
            heat_after_7s=float(hot[3499, -1]),
            recovery_ms=2 * (1 + int(np.flatnonzero(hot[3500:, 3] == 1)[0])),
            heat_after_10s_cooling=float(hot[-1, 2]),
        ),
        response={
            mode: dict(
                low_step_t90_ms=t90("low_step", 15, mode),
                high_step_t90_ms=t90("high_step", 95, mode),
                torque_gain_12hz=gain(mode),
            )
            for mode in ("nominal", "dynamic")
        },
        speed_probe_nm=dict(
            motoring=float(trace("motoring")[0, 0]),
            braking=float(trace("braking")[0, 0]),
            reversal=float(trace("reversal")[-1, 0]),
        ),
    )


def study(wsl=False):
    weights = anchors()
    cases = excitation()
    tables = native(cases, wsl)
    validation = validate(cases, tables, weights)
    return dict(
        scope="Independent 500 Hz SIL excitation, zero initial heat. Synthetic torque commands. "
        "No sensor estimates of torque, motor constants or degrees Celsius.",
        source_sha256=sha(Path(__file__)),
        header_sha256=sha(HEADER),
        probe_sha256=sha(PROBE),
        nominal_sha256=sha(ROOT / "cpp_deploy/include/drive_stress.hpp"),
        anchor_sha256=SOURCE_SHA,
        anchor_order=JOINTS,
        anchors=weights,
        provenance="Historical A-only right-leg position response estimates. Relative weights use the "
        "square root of normalized friction or inverse normalized bandwidth, clipped to "
        "[0.65,1.35] and rounded to 6 decimals. Mirror the six axes to the left leg. "
        "Remaining joints use weight 1. No absolute angle-to-torque conversion.",
        protocol="Two profiles, identical inputs. Peak requested torque 100 Nm on an illustrative "
        "axis, base tau 4 ms. Steps of 15 and 95 Nm at rest. A 7 s full command followed by "
        "10 s zero torque probes hot derating and cooling. Cold motoring and braking at 16 rad/s "
        "bypass lag. Reversal retains old torque. The sine test uses 70 Nm at 12 Hz and zero "
        "joint speed. A separate seeded test covers 29 axes with varied speeds and pole weights.",
        assumptions=dict(
            period_ms=2,
            heat_times_s=[0.35, 2.0],
            heat_fast_weight=0.7,
            thermal_knee=0.04,
            thermal_full=0.20,
            thermal_floor=0.75,
            speed_knee_rad_s=4,
            speed_full_rad_s=16,
            speed_floor=0.65,
            loss_fraction=0.03,
            lag_load=0.28,
            lag_heat=0.20,
        ),
        per_profile_joint_ticks=sum(map(len, cases.values())),
        validation=validation,
        dynamic_diagnostics={k: tables["dynamic", k][1] for k in cases},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wsl", action="store_true")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    evidence = study(args.wsl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(evidence, indent=2, allow_nan=False) + "\n").encode()
    )
    print(evidence["per_profile_joint_ticks"], evidence["validation"])
