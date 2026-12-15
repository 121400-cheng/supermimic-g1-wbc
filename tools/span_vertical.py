"""Offline vertical-reference substitution at identical pre-contact foot poses."""

from pathlib import Path
from statistics import median

import numpy as np

from tools import eval_span as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "vertical.json"


def difference(top_mm, pelvis_m, target_m, deck_m, edge_mm):
    # Hold the true relative foot section and horizontal plane fixed. If
    # estimated deck z is too low, estimated clearance increases by that error.
    now = (pelvis_m + deck_m) * 1000 - top_mm
    later = (target_m + deck_m) * 1000 - top_mm
    return dict(
        send_error_mm=now,
        impact_error_mm=later,
        drop_mm=(pelvis_m - target_m) * 1000,
        frozen_edge_mm=edge_mm - later,
    )


def accepted(ref):
    if ref["onset_ms"] is None or ref["arms"]["span"]["control"]["skip"]:
        return False
    z = ref["arms"]["relay"]["section"].get("edge_mm")
    return z is not None and z < 0


def summarize(rows, edge):
    refs = {(r["case"], r["seed"]): r for r in edge["rows"] if accepted(r)}
    require(len(rows) == len(refs) > 0, "Missing negative controls")
    records = []
    for r in rows:
        key = r["case"], r["seed"]
        require(key in refs, "Unexpected or duplicate vertical case")
        ref = refs.pop(key)
        face = ref["arms"]["relay"]["contact"]["deepest"]
        top = face["contact_mm"][2] + face["below_top_mm"]
        z = ref["arms"]["relay"]["section"]["edge_mm"]
        require(
            ref["pulse_ms"] == r["send_ms"]
            and ref["onset_ms"] - 2 == r["pre_ms"]
            and z == r["true_edge_mm"]
            and -0.90 < r["deck_m"] < -0.54
            and np.isfinite(r["goal_mm"]),
            "Invalid vertical reference",
        )
        diff = difference(top, r["pelvis_send_m"], r["pelvis_pre_m"], r["deck_m"], z)
        require(all(r[k] == v for k, v in diff.items()), "Changed vertical estimate")
        records.append(diff)
    return dict(
        n=len(rows),
        floor_requests=sum(abs(r["goal_mm"] - 3.0) < 1e-5 for r in rows),
        send_abs_mm=median(abs(r["send_error_mm"]) for r in records),
        reversed=sum(r["frozen_edge_mm"] >= 0 for r in records),
        **{k: median(r[k] for r in records) for k in records[0]},
        true_edge_mm=median(r["true_edge_mm"] for r in rows),
    )


def run():
    root = ev.ROOT
    file = ev.REVIEW / "edge.json"
    edge = ev.read(file)
    check(root / "summary.json", edge["summary_sha256"])
    index = {
        (r["actor"], r["case"]): r for r in ev.read(root / "summary.json")["episodes"]
    }
    rows = []
    for ref in edge["rows"]:
        if not accepted(ref):
            continue
        case, seed = ref["case"], ref["seed"]
        first, last = ref["pulse_ms"] // 2, ref["onset_ms"] // 2 - 1
        relay = index["relay_" + seed, case]
        span = index["span_" + seed, case]
        pose_path, log = root / relay["pose"], root / span["diag"]
        check(pose_path, relay["pose_sha256"])
        check(log, span["diag_sha256"])
        poses = np.fromfile(pose_path, dtype="<f8").reshape(-1, 37)
        with log.open() as stream:
            names = stream.readline().strip().split(",")
            for _ in range(first + 1):
                line = stream.readline().strip().split(",")
        tick = dict(zip(names, line, strict=True))
        require(
            int(tick["tick"]) == first
            and int(tick["trigger"]) == ref["foot"]
            and int(tick["skip"]) == 0
            and abs(poses[last, 0] - last * 0.002) < 1e-7,
            "Vertical clock mismatch",
        )
        face = ref["arms"]["relay"]["contact"]["deepest"]
        top = face["contact_mm"][2] + face["below_top_mm"]
        send, pre = float(poses[first, 3]), float(poses[last, 3])
        deck = float(tick["deck"])
        z = ref["arms"]["relay"]["section"]["edge_mm"]
        rows.append(
            dict(
                case=case,
                seed=seed,
                send_ms=2 * first,
                pre_ms=2 * last,
                pelvis_send_m=send,
                pelvis_pre_m=pre,
                deck_m=deck,
                goal_mm=float(tick["goal"]),
                true_edge_mm=z,
                **difference(top, send, pre, deck, z),
            )
        )
    stats = summarize(rows, edge)
    write_json(
        OUT,
        dict(
            rows=rows,
            stats=stats,
            edge_sha256=sha(file),
            source_sha256=sha(Path(__file__)),
            scope="Offline conditional diagnostic. Keep the Relay pre-impact relative foot geometry and true collision plane. Replace only vertical deck reference by the Span value logged at their common first alert. No controller replay, no future input online. The test excludes rejected and non-intersecting pairs and does not attribute other prediction errors.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
