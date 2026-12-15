"""Local 1 ms sensitivity on the five Bridge cases with changed outcomes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
from tools import bridge_review as br, eval_confluence as ec
from tools.eval_bridge import ev, ep, check, require, sha, write_json

BINARY = (
    ec.ROOT
    / "scan/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_confluence_scan_sim"
)


def flips():
    keys = set()
    for name in ("phase", "jitter"):
        arms = br.group(br.read(name)["rows"])
        for k, r in arms["pulse"].items():
            if any(r[v] != arms["brfirst"][k][v] for v in ("passed", "fall")):
                keys.add(k)
    return keys


def run(jobs):
    keys = flips()
    schedule = ev.pv.old.timings()
    items, known = ec.designs("counter")
    targets = [(c, s) for c, s in items if c["case"] + "/" + s in keys]
    require(len(targets) == 5, "Wrong counterexamples")
    arms = [f"cf{rx}{i}" for rx in ("L", "R") for i in range(7)]
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="cfscan-") as work,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(work)
        build, files, scenes = ec.prepare(root, targets)
        loader = build / "scan"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BINARY)
        sources = ec.sources()
        for f in [
            Path("tools/confluence_sweep.py"),
            *Path("tools/confluence_scan").glob("*.*"),
        ]:
            sources[f.as_posix()] = sha(f)
        spec = dict(
            arms=arms,
            native=sha(BINARY),
            sources=sources,
            cases={r["case"]: r for r, s in targets},
            scenes=scenes,
            pairs=[[r["case"], s] for r, s in targets],
            suite="sweep",
        )
        receipt = ec.ROOT / "sweep.json"
        if receipt.exists():
            require(ev.read(receipt) == spec, "Changed design")
        else:
            write_json(receipt, spec)

        def trial(job):
            case, s, arm = job
            actor = arm + "_" + s
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in files + [root / (case["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(loader, dst, actor, case, schedule, scenes)
                r = ec.metrics(dst, v, "cfdrive" if arm[2] == "R" else "cfbase")
                require(r["requests"][0]["lead"] == int(arm[-1]), "Unapplied sweep")
                if arm == "cfL6":
                    require(
                        all(r[k] == known[case["case"], s][k] for k in ep.PHYSICAL),
                        "Changed baseline",
                    )
                return r

        rows = []
        for c, s in targets:
            part = list(pool.map(trial, [(c, s, a) for a in arms]))
            rows.extend(part)
            print(
                c["case"],
                "".join(
                    "P" if r["passed"] else "F" if r["fall"] else "-" for r in part
                ),
                flush=True,
            )
    check(BINARY, spec["native"])
    br.verify_sources(sources)
    ec.OUT.mkdir(parents=True, exist_ok=True)
    write_json(
        ec.OUT / "sweep.json",
        dict(protocol=spec, protocol_sha256=sha(receipt), rows=rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    run(parser.parse_args().jobs)
