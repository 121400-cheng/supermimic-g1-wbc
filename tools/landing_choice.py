"""Follow-up: use the forecast for choosing a solver. No parameter update on these four courses."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from tools import eval_landing as ev, eval_span as sim
from tools.arc_toe import columns
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "choice.json"
ARMS = ("tide", "lite", "balance", "adaptive", "landing", "fusion")
VARIANTS = {"adaptive": "balance", "fusion": "landing"}
LINKS = ("primary", "both", "stress")
ROUTES = ((221, 93, 79), (234, -109, 82), (253, 114, 80), (267, -82, 81))
KEYS = ("passed", "fall", "clean_pass", "stop", "ticks", *ev.HASHES.values())
CRITERIA = "Strictly more passes and no additional falls vs parent and Tide, no lost clean passes. Both former failures and the old improvement must pass separately."
PATCH = """if(mode_=="lite" || (risk_ && e.hazard<.10 && std::abs(e.drift_mm)<50. && e.tilt_rad<.20)){
                    e.compact=1;
                    e.caution=0.;
                }"""


def cases():
    template = ev.matrix()
    prior = ev.prior_stage
    history = (
        template
        + prior.matrix()
        + ev.anchor_check.cases()
        + prior.prior_stage.matrix()
        + prior.prior_stage.prior_stage.matrix()
        + ev.read(prior.prior_stage.REVIEW / "priority.json")["protocol"]["cases"]
    )
    rows = [r for r in template if r["group"] == "regression"]
    for i, (width, offset, speed) in enumerate(ROUTES):
        course = f"gap{width}_offset{offset}"
        seed = 335510 + i
        require(
            all(c["course"] != course and c["seed"] != seed for c in history),
            "Reused course",
        )
        for c in template[3 + 5 * i : 8 + 5 * i]:
            if c["group"] not in LINKS:
                continue
            flags = c["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            rows.append(
                dict(
                    c,
                    case=f"{course}_v{speed}_" + c["group"],
                    course=course,
                    offset_mm=offset,
                    width_mm=width,
                    seed=seed,
                    speed_cm_s=speed,
                    flags=flags,
                )
            )
    require(len(rows) == 15, "Missing course")
    return rows


def build(path):
    subprocess.run(
        ["bash", "tools/landing_rt/build.sh", path],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    header = path / "anchor/runner/control_reach.hpp"
    s = header.read_text()
    key = 'if(mode_=="lite")e.compact=1;'
    require(s.count(key) == 1, "Stale solver hook")
    header.write_text(s.replace(key, PATCH))
    h = sha(header)
    subprocess.run(
        ["cmake", "--build", path, "--target", "g1_reach_sim", "-j", "2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    check(header, h)
    return dict(overlay=h, binary=sha(header.parent / "g1_landing_sim"))


def summarize(rows):
    expected = {c["case"]: c["group"] for c in cases()}
    ix = {(r["case"], r["seed"], r["arm"]): r for r in rows}
    require(
        len(ix) == len(rows) == 180
        and set(ix) == {(c, s, a) for c in expected for s in ev.SEEDS for a in ARMS}
        and all(expected[r["case"]] == r["group"] for r in rows),
        "Incomplete paired study",
    )
    stats = {}
    for g in ("gaps", *LINKS, "s1", "s2", "regression"):
        stats[g] = {}
        for a in ARMS:
            u = [
                r
                for r in rows
                if r["arm"] == a
                and (
                    g == r["group"]
                    or (g in ("gaps", r["seed"]) and r["group"] in LINKS)
                )
            ]
            v = {
                k: sum(r[k] for r in u)
                for k in ("passed", "fall", "clean_pass", "stop", "compact", "plans")
            }
            if a in VARIANTS:
                p = [ix[r["case"], r["seed"], VARIANTS[a]] for r in u]
                delta = [
                    int(x["passed"]) - int(y["passed"])
                    for x, y in zip(u, p, strict=True)
                ]
                v.update(
                    gains=delta.count(1),
                    losses=delta.count(-1),
                    changed=sum(
                        x["pose_sha256"] != y["pose_sha256"]
                        for x, y in zip(u, p, strict=True)
                    ),
                )
            stats[g][a] = dict(n=len(u), **v)
    decisions = {}
    for a, b in VARIANTS.items():
        block = stats["gaps"]
        v = block[a]
        decisions[a] = dict(
            generalization=all(
                v["passed"] > block[ref]["passed"]
                and v["fall"] <= block[ref]["fall"]
                and v["clean_pass"] >= block[ref]["clean_pass"]
                for ref in (b, "tide")
            ),
            regression=all(
                ix[k, s, a]["passed"]
                for k, s in zip(ev.BACK, ("s2", "s1", "s2"), strict=True)
            ),
        )
    return dict(stats=stats, decisions=decisions)


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    check(ev.BUILD / "g1_landing_sim", plan["native"]["g1_landing_sim"])
    jobs = cases()
    protocol = dict(
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        source_sha256=sha(Path(__file__)),
        cases=jobs,
        arms=list(ARMS),
        criteria=CRITERIA,
        patch=PATCH,
    )
    stamp = ev.ROOT.parent / "choice_v2_protocol.json"
    if not stamp.exists():
        write_json(stamp, protocol)
    require(ev.read(stamp) == protocol, "Follow-up protocol changed")
    with TemporaryDirectory(prefix="g1-choose-") as temp, ThreadPoolExecutor(6) as pool:
        root = Path(temp)
        future = pool.submit(build, root / "trial")
        scenes = {}
        for course, c in {c["course"]: c for c in jobs}.items():
            f = root / (course + ".mjb")
            if c["group"] == "regression":
                f.symlink_to((ev.ROOT / f.name).resolve())
                scenes[course] = spec["scenes"][course]
                check(f, scenes[course]["sha256"])
            else:
                gaps = ev.pv.old.relay.prior.step.new_scene(f, c)
                scenes[course] = dict(sha256=sha(f), gaps_m=[list(x) for x in gaps])
                ev.pv.old.relay.prior.stride.old.validate_geometry(
                    c, scenes[course]["gaps_m"]
                )
        for k, h in plan["models"].items():
            f = Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx"
            check(f, h)
            (root / (k + ".onnx")).symlink_to(f.resolve())
        meta = ev.pv.old.OLD / "relay_s1/meta.txt"
        check(meta, ev.pv.old.relay.prior.CONTROL_SHA)
        (root / "meta.txt").symlink_to(meta.resolve())
        timing = ev.pv.old.timings()
        builds = future.result()
        for a in ARMS:
            dst = root / a
            dst.mkdir()
            exe = root / "trial/anchor/runner" if a in VARIANTS else ev.BUILD.resolve()
            check(
                exe / "base/libg1_controller.so", plan["native"]["libg1_controller.so"]
            )
            (dst / "g1_span_sim").symlink_to(exe / "g1_landing_sim")
            for item in [*root.glob("*.mjb"), *root.glob("*.onnx"), root / "meta.txt"]:
                (dst / item.name).symlink_to(item)
            for s in ev.SEEDS:
                (dst / (VARIANTS.get(a, a) + "_" + s)).mkdir()

        def collect(a, s, c):
            data = root / a
            actor = VARIANTS.get(a, a) + "_" + s
            r = sim.execute(data, data, actor, c, timing, scenes)
            d = columns(
                (data / r["diag"]).read_bytes(),
                "retry gate compact trigger skip hazard drift_mm tilt_rad caution".split(),
            )
            hit = (d["trigger"] >= 0) & (d["skip"] == 0)
            compact = d["compact"] == 1
            if a in VARIANTS:
                require(
                    np.all(
                        ~compact
                        | (
                            (d["gate"] == 1)
                            & (d["hazard"] < 0.100001)
                            & (np.abs(d["drift_mm"]) < 50.001)
                            & (d["tilt_rad"] < 0.20001)
                            & (d["caution"] == 0)
                        )
                    ),
                    "Unqualified compact solve",
                )
            return dict(
                arm=a,
                seed=s,
                case=c["case"],
                group=c["group"],
                compact=int((compact & hit).sum()),
                plans=int(hit.sum()),
                **{k: r[k] for k in KEYS},
            )

        def block():
            return [
                f.result()
                for f in [
                    pool.submit(collect, a, s, c)
                    for a in ARMS
                    for s in ev.SEEDS
                    for c in jobs
                ]
            ]

        rows = block()
        print(summarize(rows)["stats"]["gaps"], flush=True)
        # The native logger requires brand new file paths. Preserve the first
        # pass until the second has been hashed, including both diagnostics.
        for a in ARMS:
            for s in ev.SEEDS:
                current = root / a / (VARIANTS.get(a, a) + "_" + s)
                current.rename(current.with_name(current.name + "_original"))
                current.mkdir()
        require(rows == block(), "Follow-up replay changed")
        base = ev.read(ev.ROOT / "summary.json")
        ix = {(r["case"], r["actor"]): r for r in base["episodes"]}
        for r in rows:
            if r["group"] == "regression" and r["arm"] not in VARIANTS:
                old = ix[r["case"], r["arm"] + "_" + r["seed"]]
                require(all(r[k] == old[k] for k in KEYS), "Prior condition changed")
        write_json(
            OUT,
            dict(
                rows=rows,
                protocol=protocol,
                scenes=scenes,
                build=builds,
                repeated=True,
                promote=False,
                **summarize(rows),
            ),
        )


if __name__ == "__main__":
    run()
