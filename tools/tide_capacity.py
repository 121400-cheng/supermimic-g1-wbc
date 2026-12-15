"""Disentangle sensing, feasible geometric lift and realized same-plane lift."""

from pathlib import Path
from statistics import median

import numpy as np
from tools import eval_tide as ev
from tools import tide_transfer as height
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

OUT = ev.REVIEW / "capacity.json"
MODES = ("span", "tide", "pose")


def summarize(rows):
    require(
        len(rows) > 0 and len({(r["case"], r["seed"]) for r in rows}) == len(rows),
        "Missing capacity history",
    )
    result = {}
    for k in MODES:
        plans = [r[k] for r in rows]
        pairs = [v for v in plans if v["net"] is not None]
        result[k] = dict(
            n=len(plans),
            paired=len(pairs),
            insufficient=sum(v["expected"] < v["reference_deficit"] for v in plans),
            positive=sum(v["net"] > 0 for v in pairs),
            would_clear=sum(v["net"] >= v["reference_deficit"] for v in pairs),
            clear=sum(v["clear"] for v in plans),
            **{
                f: median(v[f] for v in plans)
                for f in (
                    "shortfall",
                    "reference_deficit",
                    "goal",
                    "expected",
                    "bias_peak",
                    "actual_peak",
                    "pelvis_delta",
                )
            },
            median_net=median(v["net"] for v in pairs) if pairs else None,
        )
    return result


def run():
    root = ev.ROOT
    check(root / "summary.json", ev.read(ev.REVIEW / "edge.json")["summary_sha256"])
    study = ev.read(root / "summary.json")
    pose = ev.read(ev.REVIEW / "pose.json")
    check(ev.REVIEW / "edge.json", pose["edge_sha256"])
    table = {(r["actor"], r["case"]): r for r in study["episodes"]}
    original = {
        (r["seed"], r["case"]): r for r in ev.read(ev.REVIEW / "edge.json")["rows"]
    }
    rows = []
    for post in pose["rows"]:
        if not post["valid"]:
            continue
        case, seed = post["case"], post["seed"]
        ref = original[seed, case]
        t = ref["pulse_ms"] // 2
        pre = ref["onset_ms"] // 2 - 1
        require(t < pre, "Reversed contact times")
        base = table["relay_" + seed, case]
        check(root / base["pose"], base["pose_sha256"])
        y0 = np.fromfile(root / base["pose"], dtype="<f8").reshape(-1, 37)[pre]
        true = ref["arms"]["relay"]["section"]["edge_mm"]
        r = dict(case=case, seed=seed, pre_ms=pre * 2, send_ms=t * 2)
        for k in MODES:
            actor = ("tide" if k == "pose" else k) + "_" + seed
            loc = root.parent / "pose" if k == "pose" else root
            paths = table[actor, case]
            source = post if k == "pose" else paths
            for f in ("pose", "diag"):
                check(loc / paths[f], source[f + "_sha256"])
            log = loc / paths["diag"]
            alarm = height.at_alarm(log, t, ref["foot"])
            require(alarm["skip"] == 0 and alarm["goal"] > 0, "Action not authorized")
            obs = np.fromfile(loc / paths["pose"], dtype="<f8").reshape(-1, 37)
            require(
                len(obs) > pre and abs(obs[pre, 0] - 0.002 * pre) < 1e-7,
                "Censored pre-contact history",
            )
            ax = 8 + 6 * ref["foot"] + np.array([0, 3, 4])
            peak = float(np.max(np.abs(obs[pre, ax] - y0[ax])))
            with log.open() as stream:
                keys = stream.readline().strip().split(",")
                bias = np.loadtxt(
                    stream,
                    delimiter=",",
                    skiprows=t,
                    max_rows=pre - t,
                    usecols=keys.index("bias"),
                    ndmin=1,
                )
            x = post if k == "pose" else ref["arms"][k]
            cut = post["edge_mm"] if k == "pose" else x["section"].get("edge_mm")
            r[k] = dict(
                shortfall=alarm["shortfall"],
                reference_deficit=-true,
                goal=alarm["goal"],
                expected=alarm["expected"],
                net=None if cut is None else cut - true,
                clear=x["window"]["clear_since_alert_120ms"],
                bias_peak=float(np.max(bias)) * 1000,
                actual_peak=peak * 1000,
                pelvis_delta=float(obs[pre, 3] - y0[3]) * 1000,
            )
        rows.append(r)
    stats = summarize(rows)
    write_json(
        OUT,
        dict(
            source_sha256=sha(Path(__file__)),
            pose_sha256=sha(ev.REVIEW / "pose.json"),
            stats=stats,
            rows=rows,
            scope="First matched Relay deficits accepted by Span. Shortfall is forecast worst case, goal is the weighted request, expected is the linearized weighted IK projection, net the observed same-plane change at onset minus 2 ms. These refer to different geometries and times. Insufficient means expected below reference deficit, not a proof of infeasibility. Bias peak is maximum sent position overlay before that pose. Actual peak is maximum absolute change among three pitch joints at that instant relative to Relay, including whole-body and policy response. Not measured actuator tracking.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
