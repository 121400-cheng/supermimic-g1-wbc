"""Read-only comparison of the frozen Ascent C MuJoCo and MuJoCo-Warp probes."""

import csv
import gzip
import re

import numpy as np

from tools.bridge_review import ROOT, digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table
from tools.physics_parity import error, verify_trial

ARCHIVE = ROOT / "runs/g1_alignment/parity/cpu_01"
META = "runs/g1_ascent/test/initial/meta.txt"
BASE = ROOT / "review/g1-physics-parity.json"
LOCK = "3683de42e7ee6389d11dac8ca4807a659c1d4018d2f24441b609c92d8de0e138"
OUT = ROOT / "review/g1-harbor-next/05-transfer"
UNITS = ("m", "rad", "m/s", "rad/s", "Nm")
FRAME = "Z_up_wxyz"
GRID_US = np.arange(11) * 2000


def canonical(data, names, order, *, time_us, frame, units, origin):
    """Normalize translations and joint order only. No extrapolation or time warp."""
    require(frame == FRAME and tuple(units) == UNITS, "Unsupported frame or units")
    require(np.array_equal(time_us, GRID_US), "Expected 0..20 ms in 2 ms steps")
    require(
        len(names) == len(order) == len(set(names)) == 29 and set(names) == set(order),
        "Joint identities differ",
    )
    ix = [names.index(k) for k in order]
    origin = np.asarray(origin, float)
    require(origin.shape == (3,) and np.isfinite(origin).all(), "Invalid origin")
    q, v, tau = (
        np.array(data[k], dtype=np.float64, copy=True) for k in ("q", "v", "torque")
    )
    require(
        q.shape == (24, 11, 36)
        and v.shape == (24, 11, 35)
        and tau.shape == (24, 10, 29),
        "Incomplete probe block",
    )
    require(all(np.isfinite(x).all() for x in (q, v, tau)), "Nonfinite trajectory")
    require(
        abs(np.linalg.norm(q[:, :, 3:7], axis=-1) - 1).max() < 1e-5,
        "Invalid quaternion",
    )
    q[:, :, :3] -= origin
    q[:, :, 7:] = q[:, :, 7:][:, :, ix]
    v[:, :, 6:] = v[:, :, 6:][:, :, ix]
    return q, v, tau[:, :, ix]


def rotation_error(a, b):
    """Shortest orientation difference in radians, invariant to quaternion sign."""
    x, y = (q / np.linalg.norm(q, axis=-1, keepdims=True) for q in (a, b))
    plus = np.linalg.norm(x + y, axis=-1)
    minus = np.linalg.norm(x - y, axis=-1)
    return 4 * np.arctan2(np.minimum(plus, minus), np.maximum(plus, minus))


def align_events(a, b, time_us=GRID_US[1:]):
    """Compare chronological contact transitions on the post-step clock."""
    require(a is not None and b is not None, "Missing contact history")
    left, right = map(np.asarray, (a, b))
    grid = np.asarray(time_us)
    require(
        grid.ndim == 1
        and len(grid) > 0
        and np.isfinite(grid).all()
        and np.all(np.diff(grid) == 2000)
        and left.shape == right.shape == grid.shape
        and all(np.isin(x, [0, 1]).all() for x in (left, right)),
        "Invalid event samples",
    )
    require(left[0] == right[0], "Initial contact mismatch")

    def times(x):
        return grid[1:][x[1:] != x[:-1]]

    baseline, candidate = times(left), times(right)
    require(len(baseline) == len(candidate), "Unmatched transitions")
    return (candidate - baseline).tolist()


def screen_inputs(a, b):
    """Admit only matched applied command streams for replay comparisons."""
    require(
        a
        and b
        and re.fullmatch("[0-9a-f]{64}", a[0]["pre"])
        and a[0]["pre"] == b[0]["pre"],
        "Initial state mismatch",
    )
    for x, y in zip(a, b):
        require(
            all(re.fullmatch("[0-9a-f]{64}", r["applied"]) for r in (x, y)),
            "Missing command digest",
        )
        require(
            all(
                r[k] in ("-", "L", "R", "LR")
                for r in (x, y)
                for k in ("wall", "support")
            ),
            "Invalid event label",
        )
        require(
            x["now"] == y["now"]
            and x["tick"] == y["tick"]
            and int(x["now"]) == 2000 * int(x["tick"]),
            "Clock mismatch",
        )
        if x["applied"] != y["applied"]:
            return {
                "comparable": False,
                "first_command_difference_us": int(x["now"]),
                "lengths": [len(a), len(b)],
            }
    require(len(a) == len(b), "Truncated continuation")
    grid = [int(row["now"]) + 2000 for row in a]
    events = {}
    for key in ("support", "wall"):
        for side in "LR":
            streams = [[side in row[key] for row in z] for z in (a, b)]
            events[f"{key}_{side}"] = align_events(*streams, grid)
    return dict(comparable=True, frames=len(a), transition_offsets_us=events)


def harbor_controls():
    """Use logged forks to test the admission gate, not for cross-engine claims."""
    root = ROOT / "review/g1-harbor-handoff/fork"
    result = {}
    for width, folder in (("262", root / "262"), ("267", root)):
        pairs = {}
        for mode in ("noop", "shadow"):
            path = folder / f"{mode}.json"
            receipt = raw(path)
            audit = raw(folder / f"{mode}-review.json")
            require(
                audit["gate_passed"] and digest(path) == audit["receipt"],
                "Unexpected fork receipt",
            )
            traces = []
            for arm in ("normal", "child"):
                path = folder / f"{mode}-{arm}.csv.gz"
                require(digest(path) == receipt[arm]["trace"], "Unexpected trace")
                with gzip.open(path, "rt", encoding="ascii") as handle:
                    rows = list(csv.DictReader(handle))
                require(
                    len(rows) == audit[arm]["ticks"] - int(rows[0]["tick"]),
                    "Truncated trace",
                )
                traces.append(rows)
            pair = screen_inputs(*traces)
            require(pair["comparable"] == (mode == "noop"), "Invalid control pair")
            if mode == "noop":
                require(
                    not any(any(v) for v in pair["transition_offsets_us"].values()),
                    "No-op event drift",
                )
            else:
                require(
                    pair["first_command_difference_us"]
                    == audit["first_change_tick"]["applied"] * 2000,
                    "Shadow mismatch",
                )
            pairs[mode] = pair
        result[width] = pairs
    return result


def read_probe(path, receipt, names, origin):
    require(path.is_file(), f"Missing local probe {path.name}")
    require(digest(path) == receipt["artifacts"][path.name], "Changed probe")
    with np.load(path, allow_pickle=False) as data:
        if path.name == "reference.npz":
            c = data["contacts"]
            require(
                c.shape == (24, 10) and (c[:12] > 0).all() and (c[12:] == 0).all(),
                "Unexpected reference contacts",
            )
        return canonical(
            data, names, names, time_us=GRID_US, frame=FRAME, units=UNITS, origin=origin
        )


def summarize(ref, alt, ticks, names, mode, group, reported):
    s = slice(0, 12) if group == "contact" else slice(12, 24)
    a, v, t = (x[s] for x in ref)
    b, w, u = (x[s] for x in alt)
    require(error(t[:, 0], u[:, 0])["max"] <= 1e-4, "Different initial torque")
    dq = abs(a[:, :, 7:] - b[:, :, 7:])
    dv = abs(v[:, :, 6:] - w[:, :, 6:])
    dt = abs(t - u)
    pos = np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=-1)
    rot = rotation_error(a[:, :, 3:7], b[:, :, 3:7])
    bound = 0.01 if group == "contact" else 1e-4
    for i in (1, 10):
        for key, x, y in (
            ("q_rad", a[:, i, 7:], b[:, i, 7:]),
            ("dq_rad_s", v[:, i, 6:], w[:, i, 6:]),
        ):
            actual = error(x, y)
            original = reported[f"t{2 * i}_ms"][key]
            require(
                all(
                    np.isclose(actual[k], original[k], atol=1e-14, rtol=1e-10)
                    for k in ("max", "rms")
                ),
                "Historical endpoint mismatch",
            )
    # All post-step samples, including the eight interior samples not in the old report.
    for i in range(1, 11):
        row, joint = np.unravel_index(dv[:, i].argmax(), dv[:, i].shape)
        yield dict(
            mode=mode,
            reference_group=group,
            time_ms=i * 2,
            peak_joint_mrad=round(float(dq[:, i].max()) * 1000, 8),
            peak_velocity_rad_s=round(float(dv[:, i].max()), 10),
            peak_velocity_tick=ticks[row],
            peak_velocity_joint=names[joint],
            windows_above_velocity_limit=int((dv[:, i].max(axis=1) > bound).sum()),
            peak_torque_nm=round(float(dt[:, i - 1].max()), 9),
            peak_base_translation_mm=round(float(pos[:, i].max()) * 1000, 8),
            peak_base_rotation_mrad=round(float(rot[:, i].max()) * 1000, 8),
        )


def report(archive=ARCHIVE):
    require(digest(BASE) == LOCK, "Archive manifest changed")
    d = raw(BASE)
    require(
        d["regression_checks_passed"] and d["cpp"]["q_des_rad"]["max"] <= 1e-6,
        "Unverified nominal targets",
    )
    require(
        (ROOT / META).is_file() and digest(ROOT / META) == d["cpp"]["hashes"][META],
        "Required joint metadata missing or changed",
    )
    names = dict(line.split("=", 1) for line in (ROOT / META).read_text().splitlines())[
        "joint_names"
    ].split(",")
    ticks = d["cpp"]["ticks"]
    require(len(ticks) == 12 and sorted(set(ticks)) == ticks, "Invalid source ticks")
    ref = read_probe(archive / "reference.npz", d, names, [0, 0, 0])
    require(
        np.allclose(ref[0][12:, 0, 2] - ref[0][:12, 0, 2], 0.35, atol=1e-8, rtol=0)
        and np.array_equal(ref[0][12:, 0, 3:], ref[0][:12, 0, 3:])
        and np.array_equal(ref[1][12:, 0], ref[1][:12, 0]),
        "Unpaired air controls",
    )
    rows = []
    for mode in ("original", "tick", "step"):
        trial = d[mode]
        verify_trial(None if mode == "original" else mode, trial)
        phy = trial["physics"]
        require(
            phy["training"]["dt"] == phy["deployment"]["dt"] == 0.002
            and max(phy["max_abs"].values()) <= 1e-8
            and trial["target_nominal_rad"]["max"] <= 1e-6,
            "Model, clock or command mismatch",
        )
        # One common tile translation inferred from the shared initial poses.
        alt = read_probe(archive / f"warp_{mode}.npz", d, names, [-7.5, -5.6, 0])
        require(
            all(
                error(a[:, 0], b[:, 0])["max"] <= 1e-6
                for a, b in zip(ref[:2], alt[:2], strict=True)
            ),
            "Starting state or coordinate mismatch",
        )
        for group in ("contact", "air"):
            rows.extend(
                summarize(ref, alt, ticks, names, mode, group, trial["steps"][group])
            )
    evidence = dict(
        manifest=LOCK,
        source_ticks=ticks,
        windows_per_mode=24,
        distinct_warp_payloads=len(
            {d["artifacts"][f"warp_{m}.npz"] for m in ("original", "tick", "step")}
        ),
        warp_origin_m=[-7.5, -5.6, 0],
        reference="Ascent flat approach, 20 ms",
        same_target_evidence="archived nominal target checks, no per-step applied input trace",
        contact_event_alignment="blocked: Warp contact samples absent",
        independent_engine="not tested",
        harbor_closed_loop="not tested",
        velocity_limits_rad_s=dict(contact=0.01, air=0.0001),
    )
    return rows, evidence


if __name__ == "__main__":
    rows, report_data = report()
    controls = harbor_controls()
    OUT.mkdir(parents=True, exist_ok=True)
    save_table(OUT / "samples.csv", rows)
    save_once(OUT / "evidence.json", report_data)
    save_once(OUT / "controls.json", controls)
    print(
        len(rows),
        "sample summaries. Independent-engine and Harbor transfer remain unverified.",
    )
