"""Same two geometries, six fresh paired simulator seeds, no trigger filtering."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.bridge_phase import BINARY, metrics
from tools import bridge_review as br, eval_bridge as b
from tools.eval_bridge import ev, ep, sha, check, require, write_json

ARMS = ["pulse", "brfirst", "brlater", "brtail"]
SEEDS = list(range(953641, 953647))


def main():
    schedule = ev.pv.old.timings()
    files = [
        Path("tools/bridge_jitter.py"),
        *(b.OUT / (n + ".json") for n in ["repeat", "near", "phase"]),
    ]
    native = br.read("phase")["native"]
    check(BINARY, native)
    cases = []
    scenes = {}
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="bridge-jitter-") as work,
        ThreadPoolExecutor(9) as pool,
    ):
        root = Path(work)
        ep.prepare(root)
        build = root / "runner"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(BINARY)
        models = [f for f in root.iterdir() if f.suffix in (".txt", ".onnx")]
        for name, width in [("repeat", 246), ("near", 250)]:
            p = br.read(name)["protocol"]
            c = next(
                c for c in p["cases"] if c["case"] == f"gap{width}_offset99_v82_jitter"
            )
            scene = c["course"]
            path = root / (scene + ".mjb")
            ev.pv.old.relay.prior.step.new_scene(path, c)
            scenes[scene] = p["scenes"][scene]
            check(path, scenes[scene]["sha256"])
            for seed in SEEDS:
                flags = list(c["flags"])
                flags[flags.index("--seed") + 1] = str(seed)
                cases.append(
                    dict(c, case=c["case"] + f"_r{seed}", flags=flags, seed=seed)
                )
        protocol = dict(
            arms=ARMS,
            cases=cases,
            scenes=scenes,
            seeds=ev.SEEDS,
            native=native,
            sources={str(f): sha(f) for f in files},
        )
        receipt = b.BASE / "jitter.json"
        if receipt.exists():
            require(
                ev.read(receipt) == dict(protocol, seeds=list(ev.SEEDS)),
                "Changed design",
            )
        else:
            write_json(receipt, protocol)
        print("Fixed paired design", sha(receipt), flush=True)

        def trial(job):
            case, arm, s = job
            actor = arm + "_" + s
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in models + [root / (case["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(build, dst, actor, case, schedule, scenes)
                return metrics(dst, v, arm)

        jobs = [(c, a, s) for c in cases for s in ev.SEEDS for a in ARMS]
        rows = list(pool.map(trial, jobs))
    check(BINARY, native)
    br.verify_sources(protocol["sources"])
    print(br.summarize(rows)["totals"])
    write_json(
        b.OUT / "jitter.json",
        dict(protocol=protocol, protocol_sha256=sha(receipt), rows=rows),
    )


if __name__ == "__main__":
    main()
