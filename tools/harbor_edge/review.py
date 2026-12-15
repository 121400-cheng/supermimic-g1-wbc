"""Recompute a bounded backend-parity decision without a simulator or local runs."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_edge import plan as p, poses
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records as rec
from tools.harbor_timing.plan import csv_bytes, save_table

CAPTURE = "bfe4076790141db952804954db21f4aa50c1738990eabcba1997f8e6cfe46be1"
ENGINES = poses.BACKENDS


def signature(vector):
    return sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest()


def check_contact(data):
    require(
        0 <= len(data["hits"]) <= data["ncon"] < 128 and 0 <= data["nefc"] < 512,
        "Contact capacity",
    )
    used = set()
    for h in data["hits"]:
        a = h["adr"]
        n = 0 if a < 0 else (1 if h["dim"] == 1 else 2 * (h["dim"] - 1))
        rows = set(range(a, a + n))
        require(
            sorted(h["geoms"]) in ([p.DECK, f] for f in p.FEET)
            and h["dim"] in (1, 3, 4, 6)
            and a >= -1
            and len(h["row_n"]) == n
            and a + n <= data["nefc"]
            and not (rows & used)
            and len(h["pos_m"]) == len(h["foot_normal"]) == 3
            and abs(math.hypot(*h["foot_normal"]) - 1) < 1e-5,
            "Invalid geometry or constraint rows",
        )
        used.update(rows)
        force = h["normal_n"]
        require(
            force >= 0
            and all(x >= 0 for x in h["row_n"])
            and math.isclose(sum(h["row_n"]), force, rel_tol=2e-6, abs_tol=1e-7)
            and h["impulse_ns"] == p.DT * force,
            "Invalid normal force/impulse",
        )


def active(data):
    # Keep multiplicity. A capsule may contribute two constraints to one box.
    return sorted(max(h["geoms"]) for h in data["hits"] if h["adr"] >= 0)


def load(data, foot):
    return sum((h["normal_n"] for h in data["hits"] if foot in h["geoms"]), 0.0)


def ankle(row):
    return row["warp"]["ankle_rad_s"] - row["native"]["ankle_rad_s"]


def check_row(row, frame, geom):
    require(
        0 <= row["worst_index"] < 29
        and abs(ankle(row)) <= row["peak_rad_s"]
        and row["tick"] == frame[0]
        and row["input"] == signature(frame[114:178].astype("<f4")),
        "Wrong clock, force input or peak",
    )
    for k, g in zip(ENGINES, geom, strict=True):
        data = row[k]
        check_contact(data)
        require(
            np.allclose(poses.gaps(g), data["gap_m"], atol=2e-14, rtol=0),
            "Pre-solve geometry drift",
        )


def ablation(base, sham, omit):
    require(dict(sham, variant="original") == base, "Sham changed result")
    for k in ENGINES:
        b, o = base[k], omit[k]
        left = [h for h in b["hits"] if p.TARGET not in h["geoms"]]
        require(
            base["input"] == omit["input"]
            and base["state"] == omit["state"]
            and o["ncon"] == b["ncon"] - len(b["hits"]) + len(left)
            and len(o["hits"]) == len(left)
            and all(p.TARGET not in h["geoms"] for h in o["hits"])
            and b["others"] == o["others"]
            and b["gap_m"] == o["gap_m"],
            "Uncontrolled intervention",
        )
        if base["start"] == "open" or (base["start"] == "closed" and k == "native"):
            require(b == o and p.TARGET not in active(b), "Negative control changed")
        else:
            require(
                p.TARGET in active(b)
                and load(b, p.TARGET) > 0
                and o["ankle_rad_s"] - b["ankle_rad_s"] > 0.69,
                "Missing loaded target effect",
            )
    return (
        abs(ankle(base)) > 0.69
        if base["start"] == "closed"
        else abs(ankle(base)) < p.LIMIT
    ) and omit["peak_rad_s"] < p.LIMIT


def probe_rows(probes, geometry):
    idx = {(r["start"], r["inputs"], r["variant"]): r for r in probes}
    require(
        len(idx) == len(probes)
        and set(idx) == set(product(p.STARTS, p.INPUTS, p.VARIANTS)),
        "Probe coverage",
    )
    old = {(r["start"], r["inputs"]): r for r in raw(p.BASE / "restart.json")["probes"]}
    inputs = {}
    for name, folder in zip(p.INPUTS, (rec.DRIVE, p.BASE), strict=True):
        with np.load(folder / "267-half.npz") as f:
            inputs[name] = f["child"][p.AT - rec.STEPS]
    Q = poses.poses("267-half")[80:]
    result = []
    isolated = []
    for start, control in product(p.STARTS, p.INPUTS):
        base = idx[start, control, "original"]
        for k in ENGINES:
            require(
                base[k]["ankle_rad_s"] == old[start, control][k + "_rad_s"],
                "Changed restart",
            )
        for name, offset in p.VARIANTS.items():
            r = idx[start, control, name]
            j = p.STARTS.index(start) * len(poses.OFFSETS) + poses.OFFSETS.index(offset)
            require(
                r["state"] == idx[start, "open", name]["state"] and r["z_m"] == Q[j, 2],
                "Different restart",
            )
            check_row(r, inputs[control], geometry[j])
            a, b = r["native"], r["warp"]
            result.append(
                dict(
                    start=start,
                    inputs=control,
                    variant=name,
                    root_z_ulp=offset,
                    ankle_delta_rad_s=ankle(r),
                    peak_rad_s=r["peak_rad_s"],
                    native_gap34_nm=a["gap_m"][0] * 1e9,
                    warp_gap34_nm=b["gap_m"][0] * 1e9,
                    native_34_n=load(a, 34),
                    warp_34_n=load(b, 34),
                    native_35_n=load(a, 35),
                    warp_35_n=load(b, 35),
                    warp_34_ns=load(b, 34) * p.DT,
                )
            )
        isolated.append(
            ablation(base, idx[start, control, "sham"], idx[start, control, "omit34"])
        )
    return result, all(isolated)


def shadow(geometry):
    """Uses only native pre-pose. No solver output, policy ID or timing labels."""
    return bool(np.min(abs(poses.gaps(geometry))) <= p.BAND_M)


def scan_rows(scan, fixtures, probe):
    expected = [
        (key, side, i)
        for key, side in product(p.PAIRS, ("normal", "child"))
        for i in range(rec.STEPS)
    ]
    require(len(scan) == len(expected), "Missing window")
    rows = []
    for key in p.PAIRS:
        meta = raw(p.BASE / (key + ".json"))
        j = meta["joint_names"].index(p.JOINT)
        with np.load(p.BASE / (key + ".npz")) as tape:
            for side_idx, side in enumerate(("normal", "child")):
                frames = tape[side][-rec.STEPS :]
                replay = tape[side + "_closed"]
                separate = np.max(
                    abs(replay[:, 42:71] - tape[side + "_native"][:, 42:71]), axis=1
                )
                for i, frame in enumerate(frames):
                    r = scan[len(rows)]
                    geom = fixtures[key][side_idx * rec.STEPS + i]
                    require(
                        (r["pair"], r["side"], r["tick"])
                        == (key, side, rec.START[key[:3]] + i)
                        and r["z_m"]
                        == fixtures[key + "_q"][side_idx * rec.STEPS + i, 2]
                        and r["warp"]["post"] == signature(replay[i, :71])
                        and r["warp"]["ankle_rad_s"] == replay[i, 42 + j],
                        "Window continuation changed",
                    )
                    check_row(r, frame, geom)
                    if (key, side, i) == ("267-half", "child", p.AT):
                        require(
                            all(
                                probe[k] == v
                                for k, v in r.items()
                                if k not in ("pair", "side")
                            ),
                            "Broken restart bridge",
                        )
                    a, b = r["native"], r["warp"]
                    rows.append(
                        dict(
                            pair=key,
                            side=side,
                            pre_ms=r["tick"] * 2,
                            matched_rad_s=r["peak_rad_s"],
                            worst_joint=meta["joint_names"][r["worst_index"]],
                            closed_rad_s=float(separate[i]),
                            pre_gap34_um=a["gap_m"][0] * 1e6,
                            pre_gap35_um=a["gap_m"][1] * 1e6,
                            shadow=shadow(geom[0]),
                            active_diff=active(a) != active(b),
                            native34_n=load(a, 34),
                            warp34_n=load(b, 34),
                            native35_n=load(a, 35),
                            warp35_n=load(b, 35),
                        )
                    )
    return rows


def decision(rows):
    require(
        len(rows) == 4 * rec.STEPS
        and all(
            math.isfinite(r[k]) and r[k] >= 0
            for r in rows
            for k in ("matched_rad_s", "closed_rad_s")
        ),
        "Incomplete or invalid verdict inputs",
    )
    windows = []
    for key, side in product(p.PAIRS, ("normal", "child")):
        sample = [r for r in rows if r["pair"] == key and r["side"] == side]
        require(
            [r["pre_ms"] for r in sample]
            == [2 * (rec.START[key[:3]] + i) for i in range(rec.STEPS)],
            "Coverage",
        )
        flags = Counter((r["shadow"], r["matched_rad_s"] > p.LIMIT) for r in sample)
        windows.append(
            dict(
                pair=key,
                side=side,
                matched_peak=max(r["matched_rad_s"] for r in sample),
                closed_peak=max(r["closed_rad_s"] for r in sample),
                matched_over=sum(r["matched_rad_s"] > p.LIMIT for r in sample),
                closed_over=sum(r["closed_rad_s"] > p.LIMIT for r in sample),
                active_diff=sum(r["active_diff"] for r in sample),
                flagged_over=flags[True, True],
                missed=flags[False, True],
                extra=flags[True, False],
            )
        )
    passed = not any(
        s["matched_over"] or s["closed_over"] or s["active_diff"] for s in windows
    )
    return dict(
        window_parity=passed,
        windows=windows,
        limit_rad_s=p.LIMIT,
        scope="Fixed short-window retrospective SIL audit. No hardware, safety or full-route clearance.",
    )


def decompose(g):
    """Ordered replacements in the distance calculation only. No force attribution."""
    original, other = g
    test = original.copy()
    out = {"native_nm": float(poses.gaps(test)[0]) * 1e9}
    for name, cols in (
        ("center", slice(0, 3)),
        ("rotation", slice(3, 12)),
        ("size", slice(12, 15)),
    ):
        test[1, cols] = other[1, cols]
        out[name + "_nm"] = float(poses.gaps(test)[0]) * 1e9
    test[0] = other[0]
    out["deck_nm"] = float(poses.gaps(test)[0]) * 1e9
    return {k: round(v, 5) for k, v in out.items()}


def inspect(folder=p.OUT):
    p.frozen()
    path = p.OUT / "capture.json"
    require(
        digest(path) == CAPTURE
        and digest(p.OUT / "poses.json")
        == "b17f208930012993384cc2bce8396273a9f9a483076b5c3693e436709d01d099",
        "Changed reference receipts",
    )
    data = raw(folder / "capture.json")
    receipt = raw(folder / "poses.json")
    require(
        data["protocol"] == receipt["protocol"] == digest(p.OUT / "protocol.json")
        and data["device"] == "cpu"
        and receipt["sha256"] == digest(folder / "poses.npz")
        and receipt["source"] == digest(p.HERE / "poses.py")
        and data["sources"]
        == {s: digest(p.HERE / s) for s in ("plan.py", "capture.py", "distance.py")}
        and all(
            not r["resources"]["other_simulators"]
            and r["resources"]["idle_fraction"] > 0.5
            for r in (data, receipt)
        ),
        "Provenance failure",
    )
    json.dumps(data, allow_nan=False)
    with np.load(folder / "poses.npz", allow_pickle=False) as arrays:
        fixtures = {k: arrays[k] for k in arrays.files}
    for key in p.PAIRS:
        q = poses.poses(key)
        require(
            np.array_equal(fixtures[key + "_q"], q)
            and fixtures[key].shape == (len(q), 2, 3, 15)
            and np.isfinite(fixtures[key]).all(),
            "Wrong pose tape",
        )
    if folder != p.OUT:
        reference = raw(path)
        require(
            all(reference[k] == data[k] for k in ("probes", "scan", "versions")),
            "Replay differs",
        )
        with np.load(p.OUT / "poses.npz") as archived:
            require(
                all(np.array_equal(fixtures[k], archived[k]) for k in archived.files),
                "Replay pose differs",
            )
    probes = data["probes"]
    geometry = fixtures["267-half"]
    measurements, isolated = probe_rows(probes, geometry[80:])
    probe = next(
        r
        for r in probes
        if (r["start"], r["inputs"], r["variant"]) == ("closed", "closed", "original")
    )
    scan = scan_rows(data["scan"], fixtures, probe)
    summary = decision(scan)
    summary.update(
        isolated_2ms=isolated,
        ordered_gap34_nm=decompose(geometry[rec.STEPS + p.AT]),
        target_zero_force_points={
            k: sum(
                h["adr"] >= 0 and h["normal_n"] == 0
                for r in data["scan"]
                for h in r[k]["hits"]
            )
            for k in ENGINES
        },
    )
    return summary, measurements, scan


def run(folder=p.OUT, export=False, strict=False):
    summary, probes, scan = inspect(folder)
    if export:
        require(folder == p.OUT, "Export only the frozen archive")
        save_once(p.OUT / "summary.json", summary)
        save_table(p.OUT / "probes.csv", probes)
        save_table(p.OUT / "scan.csv", scan)
    require(
        summary == raw(p.OUT / "summary.json")
        and csv_bytes(probes) == (p.OUT / "probes.csv").read_bytes()
        and csv_bytes(scan) == (p.OUT / "scan.csv").read_bytes(),
        "Stale derived data",
    )
    print("Verified", len(probes), "restarts and", len(scan), "matched steps.")
    print(
        "2 ms isolation:",
        summary["isolated_2ms"],
        "Window parity:",
        summary["window_parity"],
    )
    return 2 if strict and not summary["window_parity"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help="Create missing receipt and CSVs once"
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=p.OUT,
        help="Compare a fresh, isolated capture with the archive",
    )
    parser.add_argument(
        "--require-parity",
        action="store_true",
        help="Exit 2 on verified backend disagreement",
    )
    args = parser.parse_args()
    raise SystemExit(run(args.replay_dir, args.export, args.require_parity))
