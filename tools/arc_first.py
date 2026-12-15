"""Post hoc Arc ablation. Allow only the first adaptive alarm in a rollout."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from tools import eval_arc as ev
from tools import arc_toe as toe
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json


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
    header = rt / "control_arc.hpp"
    before = header.read_text(encoding="utf8")
    for k, value in [
        ("Swing swing_;", "Swing swing_; bool seen_{};"),
        ("swing_.reset();", "swing_.reset(); seen_=false;"),
        (
            "e.applied_hit=f.hit;",
            "e.applied_hit=seen_?-1:f.hit; seen_=seen_ || f.hit>=0;",
        ),
        ("swing_.step(x,f.hit,", "swing_.step(x,e.applied_hit,"),
    ]:
        require(before.count(k) == 1, "Missing Arc ablation hook")
        before = before.replace(k, value)
    header.write_text(before, encoding="utf8")
    folder = where / "build"
    subprocess.run(["bash", rt / "build.sh", folder], check=True)
    return folder, sha(header)


def aggregate(rows):
    stats = {}
    for label in (
        "all",
        "hit",
        "miss",
        "silent",
        "repeat",
        "primary",
        "clean",
        "noise",
        "jitter",
        "dynamic",
        "both",
    ):
        sub = [
            r
            for r in rows
            if label == "all"
            or r["alarm"] == label
            or r["group"] == label
            or (label == "repeat" and r["attempts"] >= 2)
        ]
        entry = dict(n=len(sub), acted=sum(r["active"] for r in sub))
        for arm in ("relay", "first", "arc"):
            entry[arm] = {
                k: sum(r[arm][k] for r in sub)
                for k in ("passed", "clean_pass", "fall", "stop")
            }
        for candidate, reference in (
            ("first", "relay"),
            ("arc", "first"),
            ("arc", "relay"),
        ):
            entry[candidate + "_vs_" + reference] = dict(
                gains=sum(
                    r[candidate]["passed"] and not r[reference]["passed"] for r in sub
                ),
                losses=sum(
                    not r[candidate]["passed"] and r[reference]["passed"] for r in sub
                ),
            )
        stats[label] = entry
    return stats


def outcome(r):
    return {
        k: r[k] for k in ("passed", "clean_pass", "fall", "stop", *ev.HASHES.values())
    }


def run():
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    refs = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    require(doc["complete"], "Incomplete Arc study")
    cases = [c for c in ev.matrix() if c["group"] not in ("regression", "nongap")]
    with tempfile.TemporaryDirectory(prefix="arc-first-") as tmp:
        temp = Path(tmp)
        folder, header_hash = build(temp)
        for c in cases:
            file = c["course"] + ".mjb"
            shutil.copyfile(root / file, temp / file)
            check(temp / file, spec["scenes"][c["course"]]["sha256"])
        for name, h in spec["protocol"]["models"].items():
            dst = temp / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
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

        with ThreadPoolExecutor(5) as pool:
            for s in ev.SEEDS:
                (temp / ("arc_" + s)).mkdir()
            data = list(pool.map(execute, work))
            for s in ev.SEEDS:
                path = temp / ("arc_" + s)
                path.rename(temp / ("first_" + s))
                path.mkdir()
            require(data == list(pool.map(execute, work)), "Unstable timing replay")
        out = []

        for r in data:
            case = r["case"]
            prior = refs[r["actor"], case]
            ctrl = refs["relay_" + r["actor"][-2:], case]
            base = toe.load_trial(root, ctrl)
            all_pulses = toe.load_trial(root, prior)
            only = toe.load_trial(temp, r)
            first = toe.first(base["d"]["adaptive"])
            triggers = np.flatnonzero(all_pulses["d"]["trigger"] >= 0)
            require(
                toe.first(only["d"]["trigger"])
                == toe.first(all_pulses["d"]["trigger"])
                == first
                and (only["d"]["trigger"] >= 0).sum() == int(first is not None),
                "Different first pulse",
            )
            toe.prefix(
                all_pulses["poses"],
                only["poses"],
                int(triggers[1]) if len(triggers) > 1 else None,
            )
            toe.prefix(base["poses"], only["poses"], first[0] if first else None)
            alarm = "silent"
            if first:
                t, side = first
                alarm = "hit" if toe.nearest_event(base["events"][side], t) else "miss"
            d = only["d"]
            require(
                d["ff"].max() <= ev.SCREEN["max_ff_nm"]
                and d["bias"].max() <= ev.SCREEN["max_bias_rad"],
                "Bounds",
            )
            idx = only["sent"]
            active = bool(np.any((d["bias"][idx] > 0) | (d["ff"][idx] > 0)))
            if not active:
                require(
                    ctrl["pose_sha256"] == r["pose_sha256"], "Inactive rollout changed"
                )
            out.append(
                dict(
                    actor=r["actor"],
                    case=case,
                    group=r["group"],
                    alarm=alarm,
                    attempts=len(triggers),
                    active=active,
                    relay=outcome(ctrl),
                    arc=outcome(prior),
                    first=outcome(r),
                )
            )
        result = dict(
            summary_sha256=sha(root / "summary.json"),
            matrix_sha256=doc["matrix_sha256"],
            source_sha256=sha(Path(__file__)),
            header_sha256=header_hash,
            rows=out,
            stats=aggregate(out),
            repeated=len(data),
            promote=False,
            scope="Exploratory paired ablation on the same 60 conditions. Suppress every adaptive alarm after the first, even if refused. "
            "Check native pose prefix through the second attempted pulse of Arc. Labels from the unchanged Relay trajectory, no labels used at runtime. "
            "First-alert intent to treat, including plan refusal. Miss means no same-foot onset at 40..120 ms. No deployment inference.",
        )
        write_json(ev.REVIEW / "first.json", result)
        for k in ("all", "hit", "miss", "silent", "repeat"):
            print(k, result["stats"][k])


if __name__ == "__main__":
    run()
