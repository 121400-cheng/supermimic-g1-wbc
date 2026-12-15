"""Separate gating, candidate compression and cache reuse in the Confirm intervention."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from tools import eval_anchor as ev, eval_span as sim, arc_toe as csv
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

ARMS = ("short", "gate", "lite", "confirm")
OUTPUT = ev.REVIEW / "split.json"
FILES = ("csv_sha256", "pose_sha256", "drive_sha256", "servo_sha256")


def build(root, arm, libhash):
    require(arm in ARMS[1:3], "Unknown split")
    for k in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/arc_rt",
        "tools/span_rt",
        "tools/span_future",
        "tools/tide_rt",
        "tools/tide_pose",
        "tools/foresight_rt",
        "tools/cadence_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
        "tools/reach_rt",
        "tools/reach_priority",
    ):
        v = root / k
        v.parent.mkdir(exist_ok=True, parents=True)
        v.symlink_to(Path(k).resolve(), target_is_directory=True)
    rt = Path("tools/anchor_rt")
    dest = root / rt
    shutil.copytree(rt, dest)
    if arm == "gate":
        src = dest / "dispatch.inc"
        s = src.read_text()
        key = "opt.prepared=&seed_.path;"
        require(s.count(key) == 1, "Missing candidate hook")
        src.write_text(s.replace(key, "opt.prepared=nullptr;"))
    else:
        # An empty prepared branch suppresses the alternate fit bank as in
        # Confirm but retains only the current IK/rise-time alternatives.
        src = dest / "cached.inc"
        src.write_text("    if(info.prepared){}\n")
    build = root / "build"
    subprocess.run(
        ["bash", dest / "build.sh", build],
        check=True,
        timeout=220,
        stdout=subprocess.DEVNULL,
    )
    check(build / "runner/base/libg1_controller.so", libhash)
    exe = build / "runner/g1_anchor_sim"
    (root / "g1_span_sim").symlink_to(exe)
    return dict(
        binary=sha(exe), change=src.relative_to(root).as_posix(), sha256=sha(src)
    )


def summarize(rows):
    expected = {
        (s, r["case"])
        for s in ev.SEEDS
        for r in ev.matrix()
        if r["group"] in ev.GROUPS[:6]
    }
    require(
        len(rows) == len(expected) == 60
        and {(r["seed"], r["case"]) for r in rows} == expected,
        "Selection changed",
    )
    out = {}
    for i, k in enumerate(ARMS):
        group = [r["arms"][k] for r in rows]
        require(
            all(t["warm"] == 0 for t in group) if k != "confirm" else True,
            "Unexpected precomputed path",
        )
        item = {
            a: sum(r[a] for r in group)
            for a in ("passed", "fall", "clean_pass", "stop", "warm", "plans")
        }
        if i:
            base = ARMS[i - 1]
            pairs = [(r["arms"][base], r["arms"][k]) for r in rows]
            item.update(
                gains=sum(y["passed"] and not x["passed"] for x, y in pairs),
                losses=sum(x["passed"] and not y["passed"] for x, y in pairs),
                fewer_falls=sum(x["fall"] and not y["fall"] for x, y in pairs),
                more_falls=sum(y["fall"] and not x["fall"] for x, y in pairs),
                identical=sum(all(x[h] == y[h] for h in FILES) for x, y in pairs),
            )
        out[k] = item
    return out


def run():
    index = ev.ROOT / "summary.json"
    summary = ev.read(index)
    require(summary["complete"], "Incomplete campaign")
    check(ev.ROOT / "matrix.json", summary["matrix_sha256"])
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    links = {k: sha(Path(k)) for k in ("tools/anchor_split.py", "tools/eval_span.py")}
    timing = ev.pv.old.timings()
    cases = [c for c in ev.matrix() if c["group"] in ev.GROUPS[:6]]
    old = {(r["actor"], r["case"]): r for r in summary["episodes"]}

    def tags(folder, r):
        data = (folder / r["diag"]).read_bytes()
        from hashlib import sha256

        require(sha256(data).hexdigest() == r["diag_sha256"], "Changed trace")
        x = csv.columns(
            data,
            [
                "trigger",
                "skip",
                "use_warm",
                "gate",
                "candidate",
                "model_mm",
                "veto",
                "elapsed",
                "stage",
                "ff",
                "bias",
            ],
        )
        return dict(
            **{
                k: r[k]
                for k in (*ev.HASHES.values(), "passed", "fall", "stop", "clean_pass")
            },
            plans=int(((x["trigger"] >= 0) & (x["skip"] == 0)).sum()),
            warm=int(x["use_warm"].sum()),
        ), x

    with (
        TemporaryDirectory(prefix="anchor-split-") as td,
        ThreadPoolExecutor(10) as pool,
    ):
        root = Path(td)
        files = {}
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for c in cases:
            k = c["course"]
            files[k + ".mjb"] = (ev.ROOT / (k + ".mjb"), spec["scenes"][k]["sha256"])
        for key, (path, h) in files.items():
            shutil.copyfile(path, root / key)
            check(root / key, h)
        index_by_arm = {}
        builds = {}
        for arm in ARMS[1:3]:
            dst = root / arm
            builds[arm] = build(dst, arm, plan["native"]["libg1_controller.so"])
            for i in range(2):
                folder = dst / str(i)
                folder.mkdir()
                for k in files:
                    (folder / k).symlink_to(root / k)
                jobs = {}
                for s in ev.SEEDS:
                    actor = "confirm_" + s
                    (folder / actor).mkdir()
                    for c in cases:
                        jobs[s, c["case"]] = pool.submit(
                            sim.execute, dst, folder, actor, c, timing, spec["scenes"]
                        )
                block = {k: j.result() for k, j in jobs.items()}
                if i:
                    require(block == index_by_arm[arm], "Split replay changed")
                else:
                    index_by_arm[arm] = block
                print(arm, i, len(block), flush=True)
        rows = []
        for c in cases:
            for seed in ev.SEEDS:
                k = (seed, c["case"])
                v = {}
                diag = {}
                for arm in ARMS:
                    if arm in builds:
                        v[arm], diag[arm] = tags(root / arm / "0", index_by_arm[arm][k])
                    else:
                        v[arm], diag[arm] = tags(
                            ev.ROOT, old[arm + "_" + seed, c["case"]]
                        )

                def first(d):
                    hit = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
                    return int(hit[0]) if len(hit) else None

                firsts = [first(diag[k]) for k in ARMS[1:]]
                # The decision gate itself must agree before any planner can
                # affect the physical plant, even when a solver rejects it.
                end = min([x + 1 for x in firsts if x is not None], default=None)
                require(
                    all(
                        np.array_equal(
                            diag[k]["gate"][:end], diag["confirm"]["gate"][:end]
                        )
                        for k in ARMS[1:3]
                    ),
                    "Mismatched intervention history",
                )
                # Both the forward path and the no-placement reference compete
                # with the cached path. Changing the reference can change the
                # veto even if the ultimately selected path is freshly solved.
                left, right = diag["lite"], diag["confirm"]
                n = min(len(left["gate"]), len(right["gate"]))
                diff = np.flatnonzero(
                    np.logical_or.reduce(
                        [
                            left[name][:n] != right[name][:n]
                            for name in ("candidate", "skip", "model_mm", "ff", "bias")
                        ]
                    )
                )
                lead = None
                if len(diff):
                    j = int(diff[0])
                    lead = dict(
                        tick=j,
                        **{
                            a: {
                                name: float(d[name][j])
                                for name in (
                                    "gate",
                                    "trigger",
                                    "candidate",
                                    "skip",
                                    "use_warm",
                                    "veto",
                                    "model_mm",
                                )
                            }
                            for a, d in (("lite", left), ("confirm", right))
                        },
                    )
                    path_a = root / "lite" / "0" / index_by_arm["lite"][k]["pose"]
                    path_b = ev.ROOT / old["confirm_" + seed, c["case"]]["pose"]
                    csv.prefix(
                        np.fromfile(path_a, "<f8").reshape(-1, 37),
                        np.fromfile(path_b, "<f8").reshape(-1, 37),
                        j,
                    )
                same = all(v["lite"][h] == v["confirm"][h] for h in FILES)
                require(
                    same
                    or (lead and lead["lite"]["gate"] == lead["confirm"]["gate"] == 1),
                    "Unexplained physical divergence",
                )
                rows.append(
                    dict(
                        case=c["case"],
                        group=c["group"],
                        seed=seed,
                        arms=v,
                        first_difference=lead,
                    )
                )
    stats = summarize(rows)
    write_json(
        OUTPUT,
        dict(
            rows=rows,
            stats=stats,
            sources=links,
            builds=builds,
            repeated=True,
            summary_sha256=sha(index),
            matrix_sha256=summary["matrix_sha256"],
            scope="Post hoc decomposition on the same routes. Gate adds two-stage admission. Lite reduces the online candidate set. Confirm adds the actual projected preview as a candidate.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
