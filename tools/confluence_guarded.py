"""Replay the exploratory weak-support rule in an independent native build."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from tools import eval_confluence as ec
from tools.eval_bridge import ev, sha, check, require, write_json
from tools import confluence_review as cr
from tools import bridge_review as br

BINARY = (
    ec.ROOT
    / "guard/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_confluence_guard_sim"
)


def run(jobs):
    inputs = ec.sources()
    for p in [
        Path("tools/confluence_guarded.py"),
        *Path("tools/confluence_guard").glob("*.*"),
    ]:
        inputs[p.as_posix()] = sha(p)
    targets = []
    for panel in ("counter", "routes", "rest"):
        path = ec.OUT / (panel + ".json")
        inputs[path.as_posix()] = sha(path)
        p = cr.read(panel)["protocol"]
        targets.extend((p["cases"][case], s) for case, s in p["pairs"])
    require(len(targets) == 201, "Missing strata")
    native = sha(BINARY)
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="cfg-") as folder,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(folder)
        build, files, scenes = ec.prepare(root, targets)
        loader = build / "guard"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BINARY)
        spec = dict(
            native=native,
            sources=inputs,
            arms=["cfguard"],
            pairs=[[c["case"], s] for c, s in targets],
            scenes=scenes,
            gate="support < .35 and duty < .50, mean reduction > 1.50 mm^2-equivalent, clearance loss <= .10 mm, no additional wrench excess. First post only. Pulse receiver.",
            role="Exploratory after reviewing counter. No new policy weights.",
        )
        receipt = ec.ROOT / "guard.json"
        if receipt.exists():
            require(ev.read(receipt) == spec, "Guard version changed")
        else:
            write_json(receipt, spec)
        print("Locked", sha(receipt), flush=True)

        def trial(pair):
            c, s = pair
            actor = "cfguard_" + s
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(loader, dst, actor, c, schedule, scenes)
                return ec.metrics(dst, v, "cfbase")

        rows = []
        for i, r in enumerate(pool.map(trial, targets), 1):
            rows.append(r)
            if i % 40 == 0:
                print(i, flush=True)
    check(BINARY, native)
    br.verify_sources(inputs)
    data = dict(protocol=spec, protocol_sha256=sha(receipt), rows=rows)
    write_json(ec.OUT / "guard.json", data)
    print(len(rows), sum(r["passed"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=9)
    run(parser.parse_args().jobs)
