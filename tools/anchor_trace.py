"""Post-hoc diagnosis on all 24 additional conditions. No controller selection."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tools import anchor_check as rep, anchor_split as split, anchor_edge as edge
from tools import eval_anchor as ev, eval_span as sim
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

ARMS = split.ARMS
KEYS = ("passed", "fall", "clean_pass", "stop", "ticks", *ev.HASHES.values())
FIELDS = ("trigger", "skip", "model_mm", "candidate", "bias", "ff")


def compare(left, right):
    a, b = left["d"], right["d"]
    n = min(len(a["tick"]), len(b["tick"]))
    changed = np.flatnonzero(
        np.logical_or.reduce([a[k][:n] != b[k][:n] for k in FIELDS])
    )
    t = int(changed[0]) if len(changed) else None
    edge.toe.prefix(left["poses"], right["poses"], t)
    if t is None:
        return None

    def detail(tr):
        d = tr["d"]
        wall = tr["wall"][0] | tr["wall"][1]
        out = {
            k: float(d[k][t])
            for k in (
                *FIELDS,
                "gate",
                "prime_age",
                "discrepancy",
                "eta",
                "adaptive",
                "epoch",
                "veto",
                "use_warm",
            )
        }
        out["gate_reason"] = edge.REASONS[int(out["gate"])]
        out["after"] = {}
        for ms in (120, 300, 600):
            end = t + ms // 2
            if end > len(wall):
                continue
            trajectory = tr["poses"][t : end + 1, 1:4]
            out["after"][str(ms)] = dict(
                wall_ms=2 * int(wall[t:end].sum()),
                shift_mm=((trajectory[-1] - trajectory[0]) * 1000).round(3).tolist(),
                peak_tilt_deg=round(float(tr["p"]["pelvis_tilt_deg"][t:end].max()), 3),
            )
        return out

    return dict(ms=2 * t, before=detail(left), after=detail(right))


def summarize(rows, ref):
    targets = {(c["case"], s): c["group"] for c in rep.cases() for s in ev.SEEDS}
    require(
        len(rows) == 24
        and {(r["case"], r["seed"]): r["group"] for r in rows} == targets,
        "Trace coverage",
    )
    ix = {(r["case"], r["seed"], r["arm"]): r for r in ref}
    for r in rows:
        for arm in ("short", "lite", "confirm"):
            source = ix[r["case"], r["seed"], arm]
            require(
                all(source[k] == r["arms"][arm][k] for k in KEYS), "Changed replication"
            )
        for a, b in zip(ARMS, ARMS[1:]):
            if r["diff"][b] is None:
                require(
                    all(r["arms"][a][k] == r["arms"][b][k] for k in split.FILES),
                    "Unexplained divergence",
                )
    return {
        g: {
            a: {
                k: sum(r["arms"][a][k] for r in rows if g in ("all", r["group"]))
                for k in ("passed", "fall", "clean_pass")
            }
            for a in ARMS
        }
        for g in ("all", *rep.CONDITIONS)
    }


def run():
    source = ev.REVIEW / "replication.json"
    data = ev.read(source)
    jobs = rep.cases()
    require(jobs == data["protocol"]["cases"], "Replication changed")
    check(ev.ROOT / "matrix.json", data["protocol"]["matrix_sha256"])
    plan = ev.read(ev.ROOT / "matrix.json")["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    check(ev.BUILD / "g1_anchor_sim", plan["native"]["g1_anchor_sim"])
    timing = ev.pv.old.timings()
    with TemporaryDirectory(prefix="g1-trace-") as temp, ThreadPoolExecutor(8) as pool:
        root = Path(temp)
        builds = {
            k: pool.submit(
                split.build, root / k, k, plan["native"]["libg1_controller.so"]
            )
            for k in ("gate", "lite")
        }
        (root / "g1_span_sim").symlink_to((ev.BUILD / "g1_anchor_sim").resolve())
        for course, c in {c["course"]: c for c in jobs}.items():
            f = root / (course + ".mjb")
            gaps = ev.pv.old.relay.prior.step.new_scene(f, c)
            require(
                [list(x) for x in gaps] == data["scenes"][course]["gaps_m"],
                "Changed geometry",
            )
        for k, h in plan["models"].items():
            f = Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx"
            check(f, h)
            (root / (k + ".onnx")).symlink_to(f.resolve())
        meta = ev.pv.old.OLD / "relay_s1/meta.txt"
        check(meta, ev.pv.old.relay.prior.CONTROL_SHA)
        (root / "meta.txt").symlink_to(meta.resolve())
        builds = {a: f.result() for a, f in builds.items()}
        tasks = {}
        for arm in (*ARMS, "repeat"):
            folder = root / ("log_" + arm)
            folder.mkdir()
            for f in [*root.glob("*.mjb"), *root.glob("*.onnx"), root / "meta.txt"]:
                (folder / f.name).symlink_to(f)
            binary = "gate" if arm == "repeat" else arm
            for s in ev.SEEDS:
                actor = ("confirm" if binary in builds else arm) + "_" + s
                (folder / actor).mkdir()
                for c in jobs:
                    tasks[arm, s, c["case"]] = pool.submit(
                        sim.execute,
                        root / binary if binary in builds else root,
                        folder,
                        actor,
                        c,
                        timing,
                        data["scenes"],
                    )
        rows = []
        for c in jobs:
            for s in ev.SEEDS:
                raw = {k: tasks[k, s, c["case"]].result() for k in (*ARMS, "repeat")}
                require(raw.pop("repeat") == raw["gate"], "Gate re-run changed")
                trials = {
                    a: edge.load_trial(root / ("log_" + a), v) for a, v in raw.items()
                }
                diffs = {
                    b: compare(trials[a], trials[b]) for a, b in zip(ARMS, ARMS[1:])
                }
                rows.append(
                    dict(
                        case=c["case"],
                        seed=s,
                        group=c["group"],
                        arms={a: {k: v[k] for k in KEYS} for a, v in raw.items()},
                        diff=diffs,
                    )
                )
    stats = summarize(rows, data["rows"])
    write_json(
        ev.REVIEW / "trace.json",
        dict(
            rows=rows,
            stats=stats,
            builds=builds,
            replication_sha256=sha(source),
            source_sha256=sha(Path(__file__)),
            posthoc=True,
            repeated=True,
            promote=False,
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
