"""Paired post hoc replay with minimum whole-foot IK, on the frozen Arc schedule."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from tools import eval_arc as ev
from tools import arc_edge as edge
from tools import arc_toe as toe
from tools import arc_first as first
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

OUTPUT = ev.REVIEW / "sole.json"


def modify(before):
    for k, value in [
        ("the seven forward capsule ends", "all fourteen capsule ends"),
        (
            "if (h<out.toe) {out.toe=h;out.point=a;}",
            """if (h<out.toe) {out.toe=h;out.point=a;}
        const double rear=b.dot(up)-.010;
        if (rear<out.toe) {out.toe=rear;out.point=b;}""",
        ),
    ]:
        require(before.count(k) == 1, "Missing Arc ablation hook")
        before = before.replace(k, value)
    return before


def build(where):
    source = Path("tools/arc_rt")
    rt = where / source
    rt.mkdir(parents=True)
    for rel in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        (where / rel).symlink_to(Path(rel).resolve(), target_is_directory=True)
    for f in source.iterdir():
        if f.is_file():
            shutil.copyfile(f, rt / f.name)
    header = rt / "swing.hpp"
    header.write_text(modify(header.read_text(encoding="utf8")), encoding="utf8")
    folder = where / "build"
    subprocess.run(["bash", rt / "build.sh", folder], check=True)
    return folder, sha(header)


def collect(temp):
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    require(doc["complete"], "Incomplete Arc study")
    cases = [c for c in ev.matrix() if c["group"] not in ("regression", "nongap")]
    folder, header_hash = build(temp)
    for c in cases:
        file = c["course"] + ".mjb"
        shutil.copyfile(root / file, temp / file)
        check(temp / file, spec["scenes"][c["course"]]["sha256"])
    for name, h in spec["protocol"]["models"].items():
        dst = temp / (name + ".onnx")
        shutil.copyfile(
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            dst,
        )
        check(dst, h)
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    work = [("arc_" + s, c) for c in cases for s in ev.SEEDS]
    timings = ev.pv.old.timings()

    def execute(item):
        a, c = item
        return ev.execute(folder, temp, a, c, timings, spec["scenes"])

    with ThreadPoolExecutor(8) as pool:
        for s in ev.SEEDS:
            (temp / ("arc_" + s)).mkdir()
        data = list(pool.map(execute, work))
        for s in ev.SEEDS:
            path = temp / ("arc_" + s)
            path.rename(temp / ("repeat_" + s))
            path.mkdir()
        require(data == list(pool.map(execute, work)), "Unstable timing replay")
    write_json(
        temp / "capture.json",
        dict(
            data=data,
            header_sha256=header_hash,
            summary_sha256=sha(root / "summary.json"),
            repeated=len(data),
        ),
    )


def outcomes(rows):
    report = {}
    for label in (
        "all",
        "hit",
        "miss",
        "silent",
        "primary",
        "clean",
        "noise",
        "jitter",
        "dynamic",
        "both",
    ):
        sub = [r for r in rows if label in ("all", r["alarm"], r["group"])]
        s = dict(n=len(sub), acted=sum(r["active"] for r in sub))
        for name in ("relay", "arc", "sole"):
            s[name] = {
                f: sum(r[name][f] for r in sub)
                for f in ("passed", "fall", "stop", "clean_pass")
            }
        for ref in ("arc", "relay"):
            s["sole_vs_" + ref] = dict(
                gains=sum(r["sole"]["passed"] and not r[ref]["passed"] for r in sub),
                losses=sum(not r["sole"]["passed"] and r[ref]["passed"] for r in sub),
            )
        report[label] = s
    return report


def edge_stats(rows):
    fixed = [r["edge"] for r in rows if r["edge"] and r["edge"]["fixed"]]
    common = [r for r in fixed if r["sole_mm"] is not None]
    out = dict(
        fixed_n=len(fixed),
        valid=len(common),
        missing=len(fixed) - len(common),
        below=sum(r["sole_mm"] < 0 for r in common),
        median_sole_mm=edge.median([r["sole_mm"] for r in common]),
    )
    for label in ("relay", "arc"):
        changes = [r["sole_mm"] - r[label + "_mm"] for r in common]
        out["median_delta_vs_" + label + "_mm"] = edge.median(changes)
        out["up_vs_" + label] = sum(z > 1.0e-8 for z in changes)
        out["down_vs_" + label] = sum(z < -1.0e-8 for z in changes)
        out["cleared_vs_" + label] = sum(
            r[label + "_mm"] < 0 <= r["sole_mm"] for r in common
        )
        out["lost_vs_" + label] = sum(
            r["sole_mm"] < 0 <= r[label + "_mm"] for r in common
        )
    return out


def aggregate(rows):
    return dict(
        outcomes=outcomes(rows),
        arc=toe.summarize(rows, "arc"),
        sole=toe.summarize(rows, "sole"),
        sole_vs_arc=toe.paired(rows, "arc", "sole"),
        edge=edge_stats(rows),
    )


def measure(row, trial, geometry, previous):
    model, d, geoms = geometry
    x = toe.outcome(trial)
    x.update(
        actor="sole_" + trial["ref"]["actor"][-2:],
        control=None,
        window=None,
        before_mm=None,
    )
    t, side = row["pulse_ms"], row["foot"]
    if t is not None:
        x["control"] = toe.first_control(trial, t // 2, side)
    row["arms"]["sole"] = x
    row["edge"] = None
    if row["onset_ms"] is None:
        return
    onset = row["onset_ms"] // 2
    x["window"] = toe.window(trial["wall"][side], trial["events"][side], t // 2, onset)
    before = None
    if onset - 1 < len(trial["poses"]):
        pose = trial["poses"][onset - 1]
        ids = geoms[side]
        x["before_mm"] = (
            toe.toe.heights(model, d, ids, pose) - row["reference_mm"]
        ).tolist()
        before = edge.clearance(model, d, ids, pose, previous["relay"]["contacts"][0])
    row["edge"] = dict(
        fixed=previous["delta_edge_mm"] is not None,
        relay_mm=previous["relay"]["prior"]["edge_mm"],
        arc_mm=previous["arc_before_relay"]["edge_mm"],
        sole_mm=before["edge_mm"] if before else None,
        slice=before,
    )


def analyze(temp):
    import mujoco as mj

    root = ev.ROOT
    captured = ev.read(temp / "capture.json")
    patched = temp / "tools/arc_rt/swing.hpp"
    check(patched, captured["header_sha256"])
    require(
        patched.read_text(encoding="utf8")
        == modify(Path("tools/arc_rt/swing.hpp").read_text(encoding="utf8")),
        "Unexpected IK variant",
    )
    check(root / "summary.json", captured["summary_sha256"])
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    refs = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    edges = ev.read(edge.OUTPUT)
    check(toe.REPORT, edges["toe_sha256"])
    check(Path(edge.__file__), edges["source_sha256"])
    study = ev.read(toe.REPORT)
    check(Path(toe.__file__), study["source_sha256"])
    require(
        edges["summary_sha256"] == study["summary_sha256"] == captured["summary_sha256"]
        and mj.__version__ == edges["mujoco"],
        "Lineage",
    )
    labels = {
        (r["relay"]["actor"], r["case"]): r
        for r in study["rows"]
        if r["mode"] == "adaptive"
    }
    geometry = {(r["seed"], r["case"]): r for r in edges["rows"]}
    data = captured["data"]
    require(
        len(data) == captured["repeated"] == 60
        and {("relay_" + r["actor"][-2:], r["case"]) for r in data} == set(labels),
        "Wrong cohort",
    )
    rows = []
    scenes = {}
    for r in data:
        seed = r["actor"][-2:]
        case = r["case"]
        key = ("relay_" + seed, case)
        ctrl = refs[key]
        prev = refs[r["actor"], case]
        label = labels[key]
        trial = toe.load_trial(temp, r)
        d = trial["d"]
        first_alert = toe.first(d["adaptive"])
        alarm = (
            None if label["foot"] is None else (label["pulse_ms"] // 2, label["foot"])
        )
        require(
            first_alert == alarm and np.array_equal(d["adaptive"], d["trigger"]),
            "First alert mismatch",
        )
        path = root / ctrl["pose"]
        check(path, ctrl["pose_sha256"])
        base = np.fromfile(path, dtype="<f8").reshape(-1, 37)
        toe.prefix(base, trial["poses"], alarm[0] if alarm else None)
        require(
            d["ff"].max() <= ev.SCREEN["max_ff_nm"]
            and d["bias"].max() <= ev.SCREEN["max_bias_rad"],
            "Bounds",
        )
        idx = trial["sent"]
        active = bool(np.any((d["bias"][idx] > 0) | (d["ff"][idx] > 0)))
        if not active:
            require(ctrl["pose_sha256"] == r["pose_sha256"], "Unexpected correction")
        course = r["course"]
        if course not in scenes:
            path = temp / (course + ".mjb")
            check(path, spec["scenes"][course]["sha256"])
            model = mj.MjModel.from_binary_path(str(path))
            scenes[course] = (
                model,
                mj.MjData(model),
                [toe.toe.geometry(model, i) for i in (0, 1)],
            )
        row = dict(
            case=case,
            seed=seed,
            group=r["group"],
            active=active,
            pulse_ms=label["pulse_ms"],
            foot=label["foot"],
            onset_ms=label["onset_ms"],
            alarm="hit"
            if label["onset_ms"] is not None
            else "miss"
            if alarm
            else "silent",
            short=label["short"],
            reference_mm=label["reference_mm"],
            arms={"arc": label["arms"]["arc"]},
            relay=first.outcome(ctrl),
            arc=first.outcome(prev),
            sole=first.outcome(r),
        )
        measure(row, trial, scenes[course], geometry.get((seed, case)))
        rows.append(row)
    stats = aggregate(rows)
    require(
        stats["edge"]["fixed_n"] == 35 and stats["sole"]["matched"] == 39,
        "Wrong sample",
    )
    result = dict(
        summary_sha256=captured["summary_sha256"],
        matrix_sha256=doc["matrix_sha256"],
        source_sha256=sha(Path(__file__)),
        header_sha256=captured["header_sha256"],
        toe_sha256=edges["toe_sha256"],
        edge_sha256=sha(edge.OUTPUT),
        mujoco=mj.__version__,
        repeated=captured["repeated"],
        promote=False,
        rows=rows,
        stats=stats,
        scope="Post hoc replay, same 60 conditions with two identical runs. Only change in an ephemeral swing.hpp copy is the IK point and achievable-lift test, using the lowest of all fourteen capsule ends and its Jacobian. All adaptive triggers remain enabled. Uses the original causal observations only. No new evaluation split or deployment claim.",
        definitions="Identical Relay pose prefixes through the first alert. Unchanged 39 first matches, including rejections. Same-foot wall onset within +/-10 ms and any contact sample counted separately. Before_mm and pass criteria follow toe.json. Edge stats use the same Relay time minus 2 ms and deck face as edge.json, restricted to the 35 previously measured pairs, omitting missing sections without treating them as clear. Signed section height above deck in mm, positive change is upward. All-arm outcomes include misses and silent trials.",
    )
    write_json(OUTPUT, result)
    for key in ("all", "hit", "miss"):
        print(key, stats["outcomes"][key])
    print(stats["sole"], stats["sole_vs_arc"], stats["edge"])


def run():
    with tempfile.TemporaryDirectory(prefix="arc-sole-") as tmp:
        temp = Path(tmp)
        collect(temp)
        analyze(temp)


if __name__ == "__main__":
    run()
