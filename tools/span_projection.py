"""Evaluate pose prediction and calibrated margin on paired, unchanged Span scenes."""

from pathlib import Path
from hashlib import sha256
import numpy as np

from tools import (
    eval_span as ev,
    span_edge as edge,
    span_replay as replay,
    span_fit as fit,
)
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

ARMS = ("span", "future", "margin", "prior")
OUT = ev.REVIEW / "projection.json"


def estimate(pose, face, lip, age):
    w, x, y, z = pose[4:8]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    if np.cos(yaw) < 0.6:
        return None
    err = 1000 * (lip - (face["edge_x_m"] - pose[1]) / np.cos(yaw))
    return dict(
        residual_mm=float(err), inside=bool(abs(err) <= min(105, 63 + 0.23 * age))
    )


def assess(m, d, ids, base, trial, row, root):
    alert = row["pulse_ms"]
    side = row["foot"]
    t = alert // 2 if alert is not None else None
    edge.toe.prefix(base["poses"], trial["poses"], t)
    require(
        edge.toe.first(trial["d"]["adaptive"]) == edge.toe.first(base["d"]["adaptive"]),
        "Alarm prefix",
    )
    ref = trial["ref"]
    a = {
        k: ref[k] for k in ("passed", "fall", "stop", "clean_pass", *ev.HASHES.values())
    }
    a.update(control=None, window=None, section=None, location=None)
    if alert is None:
        return a
    a["control"] = edge.control(trial, t, side)
    if row["onset_ms"] is None:
        return a
    onset = row["onset_ms"] // 2
    touch = row["arms"]["relay"]["contact"]
    a["window"] = edge.window(trial["wall"][side], trial["events"][side], t, onset)
    a["section"] = edge.section(m, d, ids[side], trial["poses"], onset, touch)
    if touch and touch["single_face"] and a["control"]["skip"] == 0:
        # Use only the first alert, when physical histories still coincide.
        with (root / ref["diag"]).open() as stream:
            cols = stream.readline().strip().split(",")
            for _ in range(t + 1):
                fields = stream.readline().strip().split(",")
            lip = float(fields[cols.index("edge_x")])
            age = float(fields[cols.index("edge_age")])
        a["location"] = estimate(base["poses"][t], touch["deepest"], lip, age)
    return a


def summarize(rows):
    hits = [r for r in rows if r["onset_ms"] is not None]
    stats = {}
    for arm in ARMS:
        trials = [r["arms"][arm] for r in rows]
        match = [r["arms"][arm] for r in hits]
        pairs = [
            (r["arms"]["relay"]["section"], r["arms"][arm]["section"]) for r in hits
        ]
        valid = [
            (a["edge_mm"], b["edge_mm"])
            for a, b in pairs
            if a["status"] == b["status"] == "intersect"
        ]
        direct = [
            (r["arms"]["span"]["section"], r["arms"][arm]["section"]) for r in hits
        ]
        lifts = [
            b["edge_mm"] - a["edge_mm"]
            for a, b in direct
            if a["status"] == b["status"] == "intersect"
        ]
        actions = [r["control"] for r in match if r["control"]["skip"] == 0]
        negative = [
            r
            for r in hits
            if r["arms"]["relay"]["section"].get("edge_mm") is not None
            and r["arms"]["relay"]["section"]["edge_mm"] < 0
            and not r["arms"][arm]["control"]["skip"]
        ]
        location = [r["location"] for r in match if r["location"]]
        median = edge.edge.median
        stats[arm] = dict(
            n=len(trials),
            hits=len(match),
            acted=len(actions),
            paired=len(valid),
            direct=len(lifts),
            **{
                k: sum(v[k] for v in trials)
                for k in ("passed", "fall", "stop", "clean_pass")
            },
            gains=sum(
                x["passed"] and not r["arms"]["span"]["passed"]
                for r, x in zip(rows, trials, strict=True)
            ),
            losses=sum(
                not x["passed"] and r["arms"]["span"]["passed"]
                for r, x in zip(rows, trials, strict=True)
            ),
            below=sum(y < 0 for x, y in valid),
            delta_mm=median([y - x for x, y in valid]),
            vs_span_mm=median(lifts),
            avoided=sum(r["window"]["avoided"] for r in match),
            clear=sum(r["window"]["clear_since_alert_120ms"] for r in match),
            true_deficit=len(negative),
            predicted_zero=sum(
                r["arms"][arm]["control"]["planner"]["shortfall"] == 0 for r in negative
            ),
            located=len(location),
            median_abs_location_mm=median([abs(r["residual_mm"]) for r in location]),
            inside=sum(x["inside"] for x in location),
        )
    return stats


def run():
    import mujoco as mj

    root = ev.ROOT
    original = ev.read(root / "summary.json")
    baseline = ev.read(edge.REPORT)
    check(root / "summary.json", baseline["summary_sha256"])
    check(root / "matrix.json", baseline["matrix_sha256"])
    matrix = ev.read(root / "matrix.json")
    roots = {"span": root, **{k: replay.ROOT.with_name(k) for k in ARMS[1:]}}

    def index(doc):
        return {(r["actor"], r["case"]): r for r in doc["episodes"]}

    tables = dict(span=index(original))
    old = Path("tools/span_rt/planner.hpp").read_text(encoding="utf8")
    for k in ARMS[1:]:
        meta = ev.read(roots[k] / "capture.json")
        tables[k] = index(meta)
        require(
            meta["repeated"] == len(tables[k]) == 60
            and meta["summary_sha256"] == baseline["summary_sha256"]
            and meta["model_sha256"] == sha(fit.MODEL)
            and meta["predict_sha256"] == sha(replay.PREDICT)
            and meta["header_sha256"]
            == sha256(
                replay.modify(old, k == "margin", k == "prior").encode()
            ).hexdigest(),
            "Invalid replay model",
        )
    rows = []
    course = None
    for row in baseline["rows"]:
        name, seed = row["case"], row["seed"]
        ctrl = tables["span"]["relay_" + seed, name]
        if course != ctrl["course"]:
            course = ctrl["course"]
            scene = root / (course + ".mjb")
            check(scene, matrix["scenes"][course]["sha256"])
            m = mj.MjModel.from_binary_path(str(scene))
            d = mj.MjData(m)
            ids = [edge.toe.toe.geometry(m, side) for side in range(2)]
        base = edge.load_trial(root, ctrl)
        arms = {"relay": row["arms"]["relay"]}
        for k in ARMS:
            rec = tables[k]["span_" + seed, name]
            for field, h in ev.HASHES.items():
                check(roots[k] / rec[field], rec[h])
            trial = edge.load_trial(roots[k], rec)
            arms[k] = assess(m, d, ids, base, trial, row, roots[k])
        require(
            arms["span"]["section"] == row["arms"]["span"]["section"],
            "Different reference geometry",
        )
        rows.append(
            dict(
                case=name,
                seed=seed,
                group=row["group"],
                onset_ms=row["onset_ms"],
                arms=arms,
            )
        )
    stats = summarize(rows)
    write_json(
        OUT,
        dict(
            rows=rows,
            stats=stats,
            summary_sha256=baseline["summary_sha256"],
            edge_sha256=sha(edge.REPORT),
            future_sha256=sha(fit.OUT),
            sources={
                f.as_posix(): sha(f)
                for f in (
                    Path("tools/span_projection.py"),
                    Path("tools/span_replay.py"),
                    fit.MODEL,
                    replay.PREDICT,
                    replay.ARC_EDGE,
                    Path("tools/span_fit.py"),
                )
            },
            repeated=60 * (len(ARMS) - 1),
            promote=False,
            scope="Three post hoc variants on the same 60 conditions. Future adds bounded pose regression, Margin adds one 80 ms calibration height RMSE to the objective. Prior uses Future plus a minimum lift request based on the previous study median Relay deficit, without Margin. Same caps. "
            "Location compares selected lip vs the reference contact plane projected onto the pelvis heading at send, excluding ambiguous and rejected cases. "
            "Predicted zero counts accepted alarms whose estimated slices showed no negative clearance despite a negative reference section 2 ms before onset. "
            "This is a diagnostic across different times and uncertain poses. No geometry from evaluation is used at run time.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
