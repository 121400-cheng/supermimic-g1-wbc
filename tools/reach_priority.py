"""Prospective route replication after the Reach ablation. Separate model and evidence."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from tools import eval_reach as ev, reach_edge as ge
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

ROOT = ev.ROOT.parent / "priority"
BUILD = Path("/tmp/g1_reach_priority/runner")
ARMS = ("relay", "tide", "track", "early", "reach", "reserve")
GROUPS = ("primary", "jitter", "both")
ROUTES = ((221, -87, 81), (241, 111, 79), (254, -96, 82), (269, 85, 80))
PAIRS = (
    ("reserve", "reach"),
    ("reserve", "early"),
    ("reserve", "track"),
    ("reserve", "tide"),
    ("early", "track"),
    ("track", "tide"),
    ("reach", "tide"),
)


def cases():
    rows = []
    old = ev.matrix()
    for i, (width, offset, speed) in enumerate(ROUTES):
        course = f"gap{width}_offset{offset}"
        seed = 183953 + i
        require(
            all(
                r["course"] != course and r["seed"] != seed
                for r in old + ev.prior_stage.matrix()
            ),
            "Duplicate route",
        )
        for r in old[4 + 6 * i : 10 + 6 * i]:
            if r["group"] not in GROUPS:
                continue
            flags = r["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            case = course + f"_v{speed}_" + r["case"].split(f"_v{r['speed_cm_s']}_")[1]
            rows.append(
                dict(
                    r,
                    case=case,
                    course=course,
                    width_mm=width,
                    offset_mm=offset,
                    speed_cm_s=speed,
                    flags=flags,
                    seed=seed,
                )
            )
    require(len({r["case"] for r in rows}) == 12, "Bad sample")
    return rows


def summarize(rows):
    require(
        len(rows) == 24
        and {(r["case"], r["seed"]) for r in rows}
        == {(c["case"], s) for c in cases() for s in ev.SEEDS},
        "Priority coverage",
    )

    def stats(items):
        return {
            k: {
                field: sum(int(r["arms"][k][field]) for r in items)
                for field in ("passed", "clean_pass", "fall", "stop", "veto", "plans")
            }
            for k in ARMS
        }

    scores = {
        "all": stats(rows),
        **{g: stats([r for r in rows if r["group"] == g]) for g in GROUPS},
    }
    result = {}
    for a, b in PAIRS:
        pairs = [(r["arms"][a], r["arms"][b]) for r in rows]
        result[a + "_vs_" + b] = dict(
            gains=sum(x["passed"] and not y["passed"] for x, y in pairs),
            losses=sum(y["passed"] and not x["passed"] for x, y in pairs),
            edge=ge.paired(rows, b, a),
        )
    return dict(
        scores=scores,
        pairs=result,
        matched=len(ge.matched(rows)),
        changed=sum(r["arms"]["reserve"]["veto"] > 0 for r in rows),
    )


def process(temp, models, seed):
    import mujoco as mj

    m = mj.MjModel.from_binary_path(
        str(temp / "guard" / (models["relay"]["course"] + ".mjb"))
    )
    d = mj.MjData(m)
    ids = [ge.toe.toe.geometry(m, side) for side in range(2)]
    trials = {a: ge.load_trial(temp, models[a]) for a in ARMS}
    old = trials["reach"]
    new = trials["reserve"]
    marks = np.flatnonzero(new["d"]["candidate"] >= 100)
    first = int(marks[0]) if marks.size else None
    ge.toe.prefix(old["poses"], new["poses"], first)
    if first is None:
        require(
            all(old["ref"][h] == new["ref"][h] for h in ev.HASHES.values()),
            "Unexpected intervention",
        )
    del trials["reserve"]
    row = ge.compare(m, d, ids, trials)
    row["arms"]["reserve"] = ge.compare(
        m, d, ids, dict(relay=trials["relay"], reach=new)
    )["arms"]["reach"]
    trials["reserve"] = new
    for k, tr in trials.items():
        r = tr["ref"]
        sig = tr["d"]
        require(
            np.all(sig["bias"] <= ev.SCREEN["max_bias_rad"])
            and np.all(sig["ff"] <= ev.SCREEN["max_ff_nm"]),
            "Control limits",
        )
        row["arms"][k].update(
            clean_pass=r["clean_pass"],
            plans=int(np.sum((sig["trigger"] >= 0) & (sig["skip"] == 0))),
            veto=int(np.sum(sig["candidate"] >= 100)),
        )
    row["veto_ms"] = 2 * first if first is not None else None
    row["seed"] = seed
    return row


def run():
    import mujoco

    pv = ev.pv
    ROOT.mkdir(exist_ok=True)
    plan = ev.read(ev.ROOT / "matrix.json")["protocol"]
    sources = {
        k: sha(Path(k))
        for k in (
            "tools/reach_priority.py",
            "tools/reach_edge.py",
            "tools/reach_priority/CMakeLists.txt",
            "tools/reach_priority/reserve.inc",
            "tools/reach_priority/build.sh",
        )
    }
    for k, h in plan["sources"].items():
        check(Path(k), h)
    check(ev.BUILD / "g1_reach_sim", plan["native"]["g1_reach_sim"])
    check(BUILD / "base/libg1_controller.so", plan["native"]["libg1_controller.so"])
    scenes = {}
    sample = cases()
    stamp = ROOT / "matrix.json"
    if stamp.exists():
        scenes = ev.read(stamp)["scenes"]
    else:
        for course, c in {x["course"]: x for x in sample}.items():
            f = ROOT / (course + ".mjb")
            gaps = pv.old.relay.prior.step.new_scene(f, c)
            scenes[course] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(f))
    spec = dict(
        sources=sources,
        scenes=scenes,
        cases=sample,
        arms=list(ARMS),
        seeds=list(ev.SEEDS),
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        mujoco=mujoco.__version__,
        binary_sha256=sha(BUILD / "g1_reach_sim"),
        max_sacrifice_mm=0.5,
        criterion="More passes than Reach with no additional falls overall and no loss of sustained first-event clearance. Exploratory only.",
    )
    if not stamp.exists():
        write_json(stamp, spec)
    require(ev.read(stamp) == spec, "Follow-up inputs changed")
    timings = pv.old.timings()

    def execute(tmp, arm, c, s):
        folder = tmp / ("guard" if arm == "reserve" else "frozen")
        actor = ("reach" if arm == "reserve" else arm) + "_" + s
        return ev.prior_stage.prior_stage.execute(
            folder, folder, actor, c, timings, scenes
        )

    def collect(repeat):
        with (
            TemporaryDirectory(prefix="reach-reserve-") as scratch,
            ThreadPoolExecutor(8) as workers,
        ):
            tmp = Path(scratch)
            for k, b in (("guard", BUILD), ("frozen", ev.BUILD)):
                folder = tmp / k
                folder.mkdir()
                (folder / "g1_span_sim").symlink_to(b / "g1_reach_sim")
                for name, h in plan["models"].items():
                    f = folder / (name + ".onnx")
                    shutil.copyfile(
                        Path("runs/g1_" + name.split("_")[0])
                        / "models"
                        / name
                        / "perceptive.onnx",
                        f,
                    )
                    check(f, h)
                shutil.copyfile(pv.old.OLD / "relay_s1/meta.txt", folder / "meta.txt")
                check(folder / "meta.txt", pv.old.relay.prior.CONTROL_SHA)
                for name, scene in scenes.items():
                    f = folder / (name + ".mjb")
                    shutil.copyfile(ROOT / f.name, f)
                    check(f, scene["sha256"])
                for arm in ARMS:
                    for s in ev.SEEDS:
                        (folder / (arm + "_" + s)).mkdir()
            result = {}
            for arm in ARMS:
                jobs = {
                    (c["case"], s): workers.submit(execute, tmp, arm, c, s)
                    for c in sample
                    for s in ev.SEEDS
                }
                for key, job in jobs.items():
                    result.setdefault(key, {})[arm] = job.result()
                print("repeat" if repeat else "first", arm, len(jobs), flush=True)
            # Resolve both runners' relative file names into the same temporary root.
            for block in result.values():
                for arm, r in block.items():
                    for key in ev.HASHES:
                        r[key] = ("guard/" if arm == "reserve" else "frozen/") + r[key]
            hashes = [
                dict(
                    case=k,
                    seed=s,
                    arms={
                        arm: {h: r[h] for h in ev.HASHES.values()}
                        for arm, r in block.items()
                    },
                )
                for (k, s), block in result.items()
            ]
            if repeat:
                return hashes
            rows = [
                process(tmp, result[c["case"], s], s) for c in sample for s in ev.SEEDS
            ]
            return hashes, rows

    hashes, rows = collect(False)
    require(hashes == collect(True), "Prospective rerun mismatch")
    require(
        ev.read(stamp) == spec and all(sha(Path(k)) == v for k, v in sources.items()),
        "Inputs changed",
    )
    stats = summarize(rows)
    x, y = (stats["scores"]["all"][k] for k in ("reserve", "reach"))
    z = stats["pairs"]["reserve_vs_reach"]["edge"]
    passed = (
        x["passed"] > y["passed"]
        and x["fall"] <= y["fall"]
        and z["clear_120_gain"] >= z["clear_120_loss"]
    )
    write_json(
        ev.REVIEW / "priority.json",
        dict(
            protocol=spec,
            hashes=hashes,
            rows=rows,
            stats=stats,
            repeated=True,
            criterion_met=passed,
            promote=False,
            scope="Post hoc hypothesis, fresh routes, unchanged base and limits. Vetoed choices include any rejected at the final nominal reach check.",
        ),
    )
    print(stats["scores"]["all"], passed)


if __name__ == "__main__":
    run()
