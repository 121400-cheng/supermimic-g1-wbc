"""Exploratory ablation on already evaluated Tide cases. No controller edits."""

import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tools import tide_drive as base
from tools.arc_inverse import ROOT, check, digest

REPORT = base.REPORT.with_name("drive_switch.json")
FILTER = """// Causal activity proxy from commands observed up through this send.
            double speed_max=0.;
            for(int k:axis) {
                const int j=base+k;
                const double goal=x[j+24];
                if (ready_[base]) speed_max=std::max(speed_max,std::abs(goal-previous_[j])/.002);
                previous_[j]=static_cast<float>(goal);
            }
            ready_[base]=active;
            activity_[base]=active ? .82*activity_[base]+.18*speed_max : 0.;
            const double gain=std::clamp((.30-activity_[base])/.24,0.,1.);
"""


def variant(mode):
    check(mode in ("taper", "switch"), "Invalid branch")
    header = base.HEADER.read_text().replace('"../arc_rt/', '"arc_rt/')

    def update(old, new):
        nonlocal header
        check(header.count(old) == 1, "Controller changed")
        header = header.replace(old, new)

    if mode == "switch":
        update(
            "Joint raw_", "Joint previous_{}, activity_{}, ready_{};\n    Joint raw_"
        )
        update(
            "reset() noexcept {",
            "reset() noexcept { previous_={};activity_={};ready_={};",
        )
        update("const double knee=", FILTER + "            const double knee=")
    else:
        update(
            "const double knee=",
            "const double gain=0.;\n            const double knee=",
        )
    update("weight=std::clamp", "weight=gain*std::clamp")
    update(
        "gains[lowering?5:4]*actuator_ms",
        "(gain*gains[lowering?5:4]+(1.-gain)*(lowering?.6:.35))*actuator_ms",
    )
    return header


def execute(mode, packed):
    with tempfile.TemporaryDirectory(prefix="tide-switch-") as folder:
        path = Path(folder)
        (path / "switch.hpp").write_text(variant(mode))
        source = path / "fixture.cpp"
        source.write_text(
            base.PROBE.read_text().replace('"tide_rt/drive.hpp"', '"switch.hpp"')
        )
        lib = path / "switch.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-ffp-contract=off",
                "-O3",
                "-shared",
                "-fPIC",
                "-I",
                ROOT / "cpp_deploy/include",
                "-I",
                ROOT / "tools",
                source,
                "-o",
                lib,
            ],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(lib))
        pointer = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        dll.simulate.argtypes = [ctypes.c_int, ctypes.c_int, pointer, pointer]
        dll.simulate.restype = ctypes.c_int
        return base.simulate(dll, "tide", packed)


METRICS = (
    "tracking_rmse_mrad",
    "return_rmse_mrad",
    "after_rmse_mrad",
    "knee_abs_lag_ms",
    "effort_rms_nm",
    "reset_step_nm",
    "delivered_reset_step_nm",
    "peak_error_mrad",
)
COUNTS = ("high_joint_ticks", "cap_joint_ticks", "pd_clipped", "motor_clipped")
MODES = ("span", "tide", "taper", "switch")


def stats(rows):
    report = {}
    for group in (
        "all",
        "stationary",
        "moving",
        "small",
        "regular",
        "small_stationary",
        "small_moving",
    ):
        subset = [
            r
            for r in rows
            if group
            in ("all", r["background"], r["scale"], r["scale"] + "_" + r["background"])
        ]
        s = dict(n=len(subset))
        for mode in MODES:
            s[mode] = {k: float(np.mean([r[mode][k] for r in subset])) for k in METRICS}
            s[mode].update({k: sum(r[mode][k] for r in subset) for k in COUNTS})
        for ref in MODES[:-1]:
            comparison = {}
            for k in (*METRICS, *COUNTS):
                delta = np.array([r["switch"][k] - r[ref][k] for r in subset])
                comparison[k] = dict(
                    lower=int((delta < -1.0e-8).sum()),
                    higher=int((delta > 1.0e-8).sum()),
                    mean_delta=float(delta.mean()),
                    max_delta=float(delta.max()),
                )
            s["switch_vs_" + ref] = comparison
        report[group] = s
    return report


def study():
    original = json.loads(base.REPORT.read_bytes())
    check(
        all(digest(ROOT / k) == h for k, h in original["sources"].items()),
        "Changed input",
    )
    jobs = list(base.holdout(original["geometry"]))
    model = base.previous()["geometry"]
    packed = base.pack(model, jobs)
    rows = []
    records = [r for r in original["rows"] if r["split"] == "holdout"]
    with base.engine() as dll:
        baseline = base.simulate(dll, "background", packed)
    outputs = {k: execute(k, packed) for k in ("taper", "switch")}
    start = 0
    for r, (tag, _, _, ref, delay) in zip(records, jobs, strict=True):
        check(all(r[k] == v for k, v in tag.items()), "Wrong paired trajectory")
        row = tag.copy()
        region = slice(start, start + len(ref))
        start += len(ref)
        rx = base.span.received(delay)
        for k in MODES:
            if k in r:
                entry = r[k]
            else:
                observed = outputs[k][region]
                check(np.array_equal(observed[:, 11], rx), "Different schedule")
                entry = base.evaluate(
                    observed, baseline[region], ref, tag, rx, model["kd"]
                )
            row[k] = {v: entry[v] for v in METRICS + COUNTS}
        if tag["background"] == "stationary":
            check(row["switch"] == row["tide"], "Static path changed")
        rows.append(row)
    return dict(
        drive_sha256=digest(base.REPORT),
        source_sha256=digest(Path(__file__)),
        variants={k: hashlib.sha256(variant(k).encode()).hexdigest() for k in outputs},
        scope="Post hoc reanalysis of the same 288 cases after reviewing the moving-background regression. "
        "No new holdout, no changes to the frozen Tide header or main campaign. Simulation only. "
        "Results are conditioned on a synthetic continuous sine target. Real policy targets may be sampled, stepped or filtered.",
        method="Compile temporary header variants only. Taper retains the gradual release, reverting all fitted residual and phase terms "
        "to the Span base. Switch interpolates those same terms using an exponential average of the largest per-leg pitch-axis "
        "target speed measured by causal successive differences, 0.18 new-sample weight. Full Tide below 0.06 rad/s, taper above "
        "0.30 rad/s. The first active tick lacks a prior target. No true velocity labels or future arrivals. "
        "The operating thresholds are heuristic. Protocol, timing and metric definitions follow drive.json.",
        summary=stats(rows),
        rows=rows,
        promote=False,
    )


if __name__ == "__main__":
    result = study()
    REPORT.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    for g, s in result["summary"].items():
        for k in MODES:
            print(g, k, *[round(s[k][v], 3) for v in METRICS])
