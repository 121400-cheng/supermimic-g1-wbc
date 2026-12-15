"""Post-hoc, matched first/later interventions for every triggered Pulse replay."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tools import bridge_conditional as tail, bridge_review as br, eval_bridge as b
from tools.eval_bridge import ac, ev, ep, sha, check, require, write_json

BINARY = (
    b.BASE
    / "phase/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_bridge_phase_sim"
)


def metrics(dst, v, arm):
    r = ep.metrics(dst, v, "pulse")
    d = ac.columns(
        (dst / v["diag"]).read_bytes(),
        [
            "planPost",
            "arrival_ms",
            "packet",
            "planLead",
            "mismatch",
            "planAdmit",
            *b.FIELDS,
        ],
    )
    require(not np.any(d["mismatch"] * d["planAdmit"]), "Mismatch admitted")
    queries = []
    for j, i in enumerate(np.flatnonzero(d["planPost"])):
        history, _ = b.replay_choice("brtrim", d["arrival_ms"], d["packet"], int(i))
        require(history == [int(d[k][i]) for k in b.FIELDS[:5]], "Echo")
        lo, hi, _, recent, last = history
        require(
            lo >= 0 and d["useFeedback"][i] and not d["useAlternate"][i],
            "Feedback changed",
        )
        act = (
            arm == "brtail"
            or (arm == "brfirst" and j == 0)
            or (arm == "brlater" and j > 0)
        )
        lead = 0 if act and hi - lo >= 6 and last >= 14 and recent >= 2 else 6
        require(lead == d["planLead"][i], "Unexpected advance")
        queries.append(dict(tick=int(i), lead=lead, ack=history))
    r["requests"] = queries
    return r


def main():
    schedule = ev.pv.old.timings()
    sources = {
        str(f): sha(f)
        for f in [
            Path("tools/bridge_phase.py"),
            *Path("tools/bridge_phase").glob("*.*"),
            *(b.OUT / (p + ".json") for p in (*br.PANELS, "backtest")),
        ]
    }
    binary = sha(BINARY)
    parent = br.read("conditional")
    rows = []
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="bridge-phase-") as work,
        ThreadPoolExecutor(8) as pool,
    ):
        root = Path(work)
        ep.prepare(root)
        build = root / "runner"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(BINARY)
        files = [f for f in root.iterdir() if f.suffix in (".txt", ".onnx")]
        scenes = {}
        jobs = []
        for name in br.PANELS:
            doc = br.read(name)
            p = doc["protocol"]
            cases = {c["case"]: c for c in p["cases"]}
            for r in doc["rows"]:
                if not r["actor"].startswith("pulse_") or not br.triggered(r):
                    continue
                c = cases[r["case"]]
                k = c["course"]
                scene = p["scenes"][k]
                path = root / (k + ".mjb")
                if not path.exists():
                    ev.pv.old.relay.prior.step.new_scene(path, c)
                check(path, scene["sha256"])
                scenes[k] = scene
                for arm in ("pulse", "brfirst", "brlater", "brtail"):
                    jobs.append((c, arm, r["actor"][-2:]))
        require(
            len(jobs) == 128 and sha(tail.BINARY) == parent["protocol"]["native"],
            "Reference mismatch",
        )

        def trial(job):
            case, arm, s = job
            actor = arm + "_" + s
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in files + [root / (case["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(build, dst, actor, case, schedule, scenes)
                return metrics(dst, v, arm)

        for i, row in enumerate(pool.map(trial, jobs), 1):
            rows.append(row)
            if i % 32 == 0:
                print("Completed", i, flush=True)
    check(BINARY, binary)
    data = dict(native=binary, sources=sources, rows=rows)
    print(br.phase_stats(data)["totals"])
    write_json(b.OUT / "phase.json", data)


if __name__ == "__main__":
    main()
