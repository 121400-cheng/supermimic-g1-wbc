"""Isolate the first received additive correction before paired trajectories diverge."""

from collections import Counter
from pathlib import Path

import numpy as np

from tools import eval_foresight as ev
from tools.cadence_trace import columns, first_change, relation
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

COMPARISONS = (
    ("relay", "predict", "lift"),
    ("relay", "compensate", "lead"),
    ("combined", "foresight", "residual"),
)


def first(arr):
    idx = np.flatnonzero(arr)
    return int(idx[0]) if idx.size else None


def record(root, old, new, signal):
    def load(v, k):
        path = root / v[k]
        check(path, v[k + "_sha256"])
        return path.read_bytes()

    def pose(v):
        return np.frombuffer(load(v, "pose"), dtype="<u8").reshape(v["ticks"] + 1, 37)

    a, b = pose(old), pose(new)
    j = first_change(a, b)
    n = new["ticks"]
    d = columns(load(new, "diag"), "tick sensor_us pulse bias " + signal, n)
    p = columns(
        load(new, "csv"),
        "applied_seq stop packet_seq send_age_us left_wall right_wall",
        n,
    )
    ticks = np.flatnonzero((p["applied_seq"] > 0) & (p["stop"] == 0))
    src = p["packet_seq"][ticks].astype(int) - 1
    require(
        np.all((src >= 0) & (src <= ticks))
        and np.array_equal(d["tick"], np.arange(n))
        and np.array_equal(2000 * (ticks - src), p["send_age_us"][ticks]),
        "Unmatched packet",
    )
    i = first(d[signal][src] > 0)
    wall = first((p["left_wall"] + p["right_wall"]) > 0)
    wall_ms = None if wall is None else 2 * (wall + 1)
    rx = None if i is None else 2 * int(ticks[i])
    require(
        (j is None and len(a) == len(b)) or (i is not None and j > ticks[i]),
        "State differs before intervention",
    )
    row = dict(
        case=new["case"],
        seed=new["actor"][-2:],
        group=new["group"],
        component=signal,
        old_pass=old["passed"],
        new_pass=new["passed"],
        old_fall=old["fall"],
        new_fall=new["fall"],
        first_wall_ms=wall_ms,
        first_component_rx_ms=rx,
        relation=relation(rx, wall_ms),
        first_pose_difference_ms=None if j is None else 2 * j,
        unchanged=j is None,
        old_pose=old["pose_sha256"],
        new_pose=new["pose_sha256"],
    )
    if i is not None:
        k = int(src[i])
        row.update(
            sensor_ms=float(d["sensor_us"][k] / 1000),
            send_ms=2 * k,
            amount_mrad=float(1000 * d[signal][k]),
            combined_peak_mrad=float(1000 * d["bias"][k]),
        )
        if signal != "lead":
            hits = np.flatnonzero(d["pulse"][: k + 1] >= 0)
            require(len(hits) > 0 and k - hits[-1] < 36, "Missing event")
            pulse = int(hits[-1])
            row.update(pulse_ms=2 * pulse, foot=int(d["pulse"][pulse]))
    return row


def run(root=ev.ROOT):
    doc = ev.read(root / "summary.json")
    require(doc["complete"], "Unfinished study")
    index = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    stats = {}
    for left, right, signal in COMPARISONS:
        rows = [
            record(
                root,
                index[left + "_" + s, c["case"]],
                index[right + "_" + s, c["case"]],
                signal,
            )
            for c in ev.matrix()
            for s in ev.SEEDS
        ]
        stats[signal] = dict(
            before=left,
            after=right,
            n=len(rows),
            identical=sum(r["unchanged"] for r in rows),
            relation=dict(Counter(r["relation"] for r in rows)),
            changes=[r for r in rows if r["old_pass"] != r["new_pass"]],
            rows=rows,
        )
    return dict(
        summary_sha256=sha(root / "summary.json"),
        source_sha256=sha(Path(__file__)),
        data=stats,
        scope="First received packet with a non-zero requested component before final projection. Compare the new arm's first wall timestamp. "
        "Prefix equality uses 37 float64 pose entries including time and the initial state. Effects can be cancelled. "
        "A matching prefix establishes order only, not a causal account of the final result.",
    )


if __name__ == "__main__":
    out = run()
    write_json(ev.REVIEW / "trace.json", out)
    for name, v in out["data"].items():
        print(name, v["n"], v["identical"], v["relation"], len(v["changes"]))
