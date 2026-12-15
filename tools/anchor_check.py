"""One locked replication of candidate compression on four additional routes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tools import eval_anchor as ev, anchor_split as split, eval_span as sim
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

ROOT = ev.ROOT.parent / "replication"
ARMS = ("tide", "short", "lite", "confirm")
ROUTES = ((226, -123, 81), (244, 104, 80), (258, -111, 82), (272, 98, 79))
CONDITIONS = ("primary", "jitter", "both")


def cases():
    old = ev.matrix()
    prior = ev.prior_stage
    history = (
        old
        + prior.matrix()
        + prior.prior_stage.matrix()
        + ev.read(prior.REVIEW / "priority.json")["protocol"]["cases"]
    )
    rows = []
    for i, (width, offset, speed) in enumerate(ROUTES):
        name = f"gap{width}_offset{offset}"
        seed = 289001 + i
        require(
            all(c["seed"] != seed and c["course"] != name for c in history),
            "Reused route",
        )
        for c in old[4 + 6 * i : 10 + 6 * i]:
            if c["group"] not in CONDITIONS:
                continue
            flags = c["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            case = name + f"_v{speed}_" + c["case"].split(f"_v{c['speed_cm_s']}_")[1]
            rows.append(
                dict(
                    c,
                    case=case,
                    course=name,
                    seed=seed,
                    speed_cm_s=speed,
                    flags=flags,
                    width_mm=width,
                    offset_mm=offset,
                )
            )
    require(len(rows) == 12, "Wrong coverage")
    return rows


def summarize(rows):
    ix = {(r["case"], r["seed"], r["arm"]): r for r in rows}
    require(
        len(ix) == len(rows) == 96
        and set(ix)
        == {(c["case"], s, a) for c in cases() for s in ev.SEEDS for a in ARMS},
        "Unmatched cases",
    )
    result = {}
    for g in ("all", *CONDITIONS, *ev.SEEDS):
        items = [r for r in rows if g in ("all", r["group"], r["seed"])]
        group = {}
        for arm in ARMS:
            block = [r for r in items if r["arm"] == arm]
            group[arm] = dict(
                n=len(block),
                **{
                    f: sum(x[f] for x in block)
                    for f in ("passed", "fall", "clean_pass", "stop")
                },
            )
            ref = [ix[x["case"], x["seed"], "lite"] for x in block]
            changes = [
                int(x["passed"]) - int(y["passed"])
                for x, y in zip(ref, block, strict=True)
            ]
            group[arm].update(
                lite_gains=changes.count(1), lite_losses=changes.count(-1)
            )
        result[g] = group
    return result


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    check(ev.BUILD / "g1_anchor_sim", plan["native"]["g1_anchor_sim"])
    ROOT.mkdir(exist_ok=True, parents=True)
    jobs = cases()
    stamp = ROOT / "study.json"
    protocol = dict(
        cases=jobs,
        arms=list(ARMS),
        split_sha256=sha(ev.REVIEW / "split.json"),
        source_sha256=sha(Path(__file__)),
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        criterion="Strict pass gain vs both Confirm and Short without more falls vs either. No promotion.",
    )
    if not stamp.exists():
        write_json(stamp, protocol)
    require(ev.read(stamp) == protocol, "Changed plan")
    with (
        TemporaryDirectory(prefix="lite-replication-") as temp,
        ThreadPoolExecutor(10) as pool,
    ):
        root = Path(temp)
        builds = split.build(
            root / "compact", "lite", plan["native"]["libg1_controller.so"]
        )
        (root / "g1_span_sim").symlink_to((ev.BUILD / "g1_anchor_sim").resolve())
        scenes = {}
        files = {}
        for k, c in {r["course"]: r for r in jobs}.items():
            f = root / (k + ".mjb")
            gaps = ev.pv.old.relay.prior.step.new_scene(f, c)
            scenes[k] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(f))
            ev.pv.old.relay.prior.stride.old.validate_geometry(c, scenes[k]["gaps_m"])
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for key, (path, h) in files.items():
            shutil.copyfile(path, root / key)
            check(root / key, h)
        schedule = ev.pv.old.timings()

        def collect(i):
            tasks = []
            for arm in ARMS:
                folder = root / f"{arm}_{i}"
                folder.mkdir()
                for key in [*files, *(k + ".mjb" for k in scenes)]:
                    (folder / key).symlink_to(root / key)
                exe = root / "compact" if arm == "lite" else root
                for s in ev.SEEDS:
                    actor = ("confirm" if arm == "lite" else arm) + "_" + s
                    (folder / actor).mkdir()
                    for c in jobs:
                        tasks.append(
                            (
                                arm,
                                s,
                                pool.submit(
                                    sim.execute, exe, folder, actor, c, schedule, scenes
                                ),
                            )
                        )
            items = []
            for a, s, t in tasks:
                r = t.result()
                items.append(
                    dict(
                        arm=a,
                        seed=s,
                        **{
                            k: r[k]
                            for k in (
                                "case",
                                "group",
                                "passed",
                                "clean_pass",
                                "stop",
                                "fall",
                                "ticks",
                                *ev.HASHES.values(),
                            )
                        },
                    )
                )
            return items

        rows = collect(0)
        require(rows == collect(1), "Physical replay changed")
    stats = summarize(rows)
    a = stats["all"]["lite"]
    passed = all(
        a["passed"] > stats["all"][k]["passed"] and a["fall"] <= stats["all"][k]["fall"]
        for k in ("confirm", "short")
    )
    write_json(
        ev.REVIEW / "replication.json",
        dict(
            rows=rows,
            protocol=protocol,
            build=builds,
            scenes=scenes,
            stats=stats,
            criterion_met=passed,
            repeated=True,
            promote=False,
        ),
    )
    print(stats["all"], passed)


if __name__ == "__main__":
    run()
