"""Reconstruct the first observed intervention difference in the frozen Cadence runs."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/g1_cadence/eval"
OUT = ROOT / "review/g1-cadence/trace.json"
SUMMARY = "b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee"
PAIRS = (("pivot", "stagger"), ("stagger", "cadence"), ("pivot", "filtered"))


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return raw


def columns(raw, names, n):
    head = raw.partition(b"\n")[0].decode().strip().split(",")
    keys = names.split()
    values = np.loadtxt(
        io.BytesIO(raw),
        delimiter=",",
        skiprows=1,
        usecols=[head.index(k) for k in keys],
        ndmin=2,
    )
    if values.shape != (n, len(keys)) or not np.isfinite(values).all():
        raise ValueError("Invalid telemetry shape or nonfinite values")
    return dict(zip(keys, values.T))


def load_arm(row):
    def read(k):
        return checked(DATA / row[k], row[k + "_sha256"])

    n = row["ticks"]
    tick = np.arange(n)
    p = columns(
        read("csv"),
        "t stop policy_seq applied_seq sensor_age_us send_age_us packet_seq left_wall right_wall",
        n,
    )
    d = columns(read("diag"), "tick sensor_us seq cut bias", n)
    pose = np.frombuffer(read("pose"), dtype="<f8").reshape(n + 1, 37)
    if (
        row["timed"]
        or row["dynamic"]
        or not np.array_equal(tick, d["tick"])
        or not np.array_equal(p["policy_seq"], d["seq"])
        or not np.array_equal(d["sensor_us"], 2000 * tick - p["sensor_age_us"])
        or not np.allclose(p["t"], 0.002 * (tick + 1), atol=1e-8, rtol=0)
        or not np.allclose(pose[:, 0], 0.002 * np.arange(n + 1), atol=1e-8, rtol=0)
        or not np.isfinite(pose).all()
    ):
        raise ValueError(f"Clock or pose mismatch: {row['csv']}")
    good = np.flatnonzero((p["applied_seq"] > 0) & (p["stop"] == 0))
    src = p["packet_seq"][good].astype(int) - 1
    if (
        np.any(src < 0)
        or np.any(src > good)
        or not np.array_equal(src + 1, p["packet_seq"][good])
        or not np.array_equal(2000 * (good - src), p["send_age_us"][good])
        or not np.array_equal(d["seq"][src], p["applied_seq"][good])
    ):
        raise ValueError(f"Receive mapping mismatch: {row['csv']}")
    received = np.zeros((n, 2))
    received[good] = np.column_stack((d["cut"][src], d["bias"][src]))
    source = np.full(n, -1)
    source[good] = src
    wall = np.flatnonzero((p["left_wall"] > 0) | (p["right_wall"] > 0))
    if bool(wall.size) != row["wall"]:
        raise ValueError(f"Wall flag mismatch: {row['csv']}")
    return dict(
        pose=pose,
        received=received,
        source=source,
        sensor=d["sensor_us"],
        wall_ms=int(wall[0] + 1) * 2 if wall.size else None,
        result={k: row[k] for k in ("passed", "fall", "clean_pass", "stop", "pit")},
    )


def first_change(a, b):
    n = min(len(a), len(b))
    delta = np.flatnonzero(np.any(a[:n] != b[:n], axis=1))
    return int(delta[0]) if delta.size else None


def relation(rx, wall):
    if rx is None:
        return "no_difference"
    if wall is None:
        return "never_wall"
    return "before" if rx < wall else "same_time" if rx == wall else "after"


def compare(a, b):
    arms = (a, b)
    i = first_change(a["received"], b["received"])
    rx = None if i is None else 2 * i
    j = first_change(a["pose"].view("<u8"), b["pose"].view("<u8"))
    wall = min((x["wall_ms"] for x in arms if x["wall_ms"] is not None), default=None)

    def event(x):
        out = dict(
            **x["result"],
            wall_ms=x["wall_ms"],
            relation=relation(rx, x["wall_ms"]),
            ticks=len(x["received"]),
        )
        if i is not None:
            k = int(x["source"][i])
            out.update(
                send_ms=k * 2 if k >= 0 else None,
                sensor_ms=x["sensor"][k] / 1000 if k >= 0 else None,
                cut=x["received"][i, 0],
                bias_rad=x["received"][i, 1],
            )
        return out

    def flip(key):
        old, new = (x["result"][key] for x in arms)
        if old == new:
            return "both" if old else "neither"
        return "gain" if new else "loss"

    direction = []
    if i is not None:
        for name, diff in zip(
            ("unload", "bias_magnitude"), b["received"][i] - a["received"][i]
        ):
            if diff:
                direction.append(("more_" if diff > 0 else "less_") + name)
    return dict(
        old=event(a),
        new=event(b),
        pass_change=flip("passed"),
        clean_change=flip("clean_pass"),
        first_rx_difference_ms=rx,
        first_wall_ms=wall,
        relation=relation(rx, wall),
        direction=direction,
        first_pose_difference_ms=None if j is None else j * 2,
        pose_prefix_equal=(j is None or (i is not None and j > i)),
        equal_length=len(a["received"]) == len(b["received"]),
    )


def aggregate(rows):
    def count(k):
        return dict(sorted(Counter(r[k] for r in rows).items()))

    return dict(
        n=len(rows),
        relation=count("relation"),
        pass_change=count("pass_change"),
        clean_change=count("clean_change"),
        pose_prefix_equal=sum(r["pose_prefix_equal"] for r in rows),
        directions=dict(Counter("+".join(r["direction"]) or "none" for r in rows)),
        by_relation={
            k: dict(Counter(r["pass_change"] for r in rows if r["relation"] == k))
            for k in count("relation")
        },
        flips=[r["id"] for r in rows if r["pass_change"] in ("gain", "loss")],
        clean_flips=[r["id"] for r in rows if r["clean_change"] in ("gain", "loss")],
        identical_full_poses=sum(
            r["equal_length"] and r["first_pose_difference_ms"] is None for r in rows
        ),
    )


def highlights(pairs):
    """Include every pass and clean-pass flip, even when the overall pass rate is flat."""
    out = []
    for name, rows in pairs.items():
        for r in rows:
            if not {r["pass_change"], r["clean_change"]}.intersection({"gain", "loss"}):
                continue
            out.append(
                dict(
                    pair=name,
                    id=r["id"],
                    pass_change=r["pass_change"],
                    clean_change=r["clean_change"],
                    first_wall_ms=r["first_wall_ms"],
                    sensor_ms=r["new"].get("sensor_ms"),
                    send_ms=r["new"].get("send_ms"),
                    rx_ms=r["first_rx_difference_ms"],
                    pose_ms=r["first_pose_difference_ms"],
                    direction=r["direction"],
                )
            )
    return out


def build():
    doc = json.loads(checked(DATA / "summary.json", SUMMARY))
    matrix = json.loads(checked(DATA / "matrix.json", doc["matrix_sha256"]))
    cases = [
        c for c in matrix["protocol"]["cases"] if c["group"] in ("primary", "noise")
    ]
    if not doc["complete"] or len(cases) != 15:
        raise ValueError("Incomplete experiment")
    index = {(r["case"], r["actor"]): r for r in doc["episodes"]}
    if len(index) != len(doc["episodes"]):
        raise ValueError("Duplicate episode")
    pairs = {f"{a}_to_{b}": [] for a, b in PAIRS}
    for c in cases:
        for seed in ("s1", "s2"):
            arms = {}
            for actor in sorted({name for pair in PAIRS for name in pair}):
                r = index[c["case"], f"{actor}_{seed}"]
                if any(
                    r[k] != c[k] for k in ("case", "group", "seed", "profile", "course")
                ):
                    raise ValueError("Case mismatch")
                arms[actor] = load_arm(r)
            for a, b in PAIRS:
                pairs[f"{a}_to_{b}"].append(
                    dict(
                        id=f"{seed}/{c['case']}",
                        group=c["group"],
                        **compare(arms[a], arms[b]),
                    )
                )
    return dict(
        schema=1,
        summary_sha256=SUMMARY,
        matrix_sha256=doc["matrix_sha256"],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Frozen deterministic primary + noise. Verified CSV, diagnostics and pose for 120 episodes.",
        clock="Simulation ms. Receiver at 2*k before integration, wall first observed at 2*(k+1). Relation uses earlier arm wall. Equal timestamps do not establish causation.",
        limits="First exact difference in received peak gain cut and absolute bias, common prefix only. No joint, side or bias sign inference. Poses include initial and pre-integration state. No difference checks all shared poses. Outcomes are paired associations.",
        summary={name: aggregate(rows) for name, rows in pairs.items()},
        highlights=highlights(pairs),
        pairs=pairs,
    )


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(data["summary"], indent=2))
