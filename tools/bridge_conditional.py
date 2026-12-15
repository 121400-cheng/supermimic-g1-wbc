"""Post-hoc Bridge condition, with independent matched test on unseen courses."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools import eval_bridge as b
from tools.eval_bridge import ac, ep, ev, require, write_json, sha, check

BINARY = (
    b.BASE
    / "tail/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_bridge_tail_sim"
)
EXTRA = (
    (221, 107, 81),
    (235, -99, 80),
    (245, 113, 82),
    (259, -115, 79),
    (264, 105, 80),
)
ARMS = ("pulse", "brtrim", "brtail", "defer")


def design(original):
    source = original["protocol"]["cases"]
    prior = ev.read(ep.REVIEW / "routes.json")["protocol"]["cases"]
    grid = ev.read(ep.REVIEW / "local.json")["protocol"]["cases"]
    used = source + prior + grid
    for stage in (
        "accord",
        "pact",
        "strata",
        "tempo",
        "landing",
        "anchor",
        "reach",
        "tide",
        "span",
        "arc",
        "foresight",
        "cadence",
        "pivot",
        "rebound",
        "relay",
    ):
        path = (
            ev.ROOT / "matrix.json"
            if stage == "accord"
            else Path(f"runs/g1_{stage}/eval/matrix.json")
        )
        if path.exists():
            used.extend(ev.read(path)["protocol"]["cases"])
    for i, (width, offset, speed) in enumerate(EXTRA):
        name = f"gap{width}_offset{offset}"
        seed = 905337 + i
        require(
            not any(r["course"] == name or r["seed"] == seed for r in used),
            "Historical overlap " + name,
        )
        for group in ("early", "jitter", "stress"):
            c = [r for r in source if r["group"] == group][i]
            flags = list(c["flags"])
            flags[flags.index("--seed") + 1] = str(seed)
            yield dict(
                c,
                case=f"{name}_v{speed}_{group}",
                course=name,
                width_mm=width,
                offset_mm=offset,
                speed_cm_s=speed,
                seed=seed,
                flags=flags,
            )


def metrics(dst, v, arm):
    # brtail changes the planning lead only. All three feedback arms must
    # satisfy the original Pulse sender/receiver and 6 ms adoption checks.
    r = ep.metrics(dst, v, "defer" if arm == "defer" else "pulse")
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
    events = []
    for i in np.flatnonzero(d["planPost"]):
        history, choice = b.replay_choice(
            "brtrim" if arm == "brtail" else arm, d["arrival_ms"], d["packet"], int(i)
        )
        require(history == [int(d[k][i]) for k in b.FIELDS[:5]], "Echo")
        lead = choice[0]
        if arm == "brtail":
            lo, hi, _, recent, last = history
            require(lo >= 0, "Invalid echo")
            lead = 0 if hi - lo >= 6 and last >= 14 and recent >= 2 else 6
        require(lead == d["planLead"][i], "Unexpected advance")
        events.append(dict(tick=int(i), lead=lead, ack=history))
    r["requests"] = events
    return r


def main():
    fresh = b.OUT / "fresh.json"
    original = ev.read(fresh)
    spec = original["protocol"]
    frozen = {
        str(p): sha(p)
        for p in [Path(__file__), fresh, *Path("tools/bridge_tail").glob("*.*")]
    }
    for name, digest in spec["source"].items():
        check(Path(name), digest)
    schedule = ev.pv.old.timings()
    routes = ev.read(ep.REVIEW / "routes.json")["protocol"]
    centre = next(c for c in routes["cases"] if c["case"] == b.CENTRE)
    new = list(design(original))
    replay = [
        c for c in spec["cases"] if c["group"] in ("early", "light", "jitter", "stress")
    ] + [centre]
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="tail-") as td,
        ThreadPoolExecutor(7) as pool,
    ):
        root = Path(td)
        ep.prepare(root)
        build = root / "runner"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(BINARY)
        files = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]
        scenes = {}
        for c in new + replay:
            k = c["course"]
            if k in scenes:
                continue
            path = root / (k + ".mjb")
            geom = ev.pv.old.relay.prior.step.new_scene(path, c)
            scenes[k] = dict(gaps_m=[list(g) for g in geom], sha256=sha(path))
            ev.pv.old.relay.prior.stride.old.validate_geometry(c, scenes[k]["gaps_m"])
            if c in replay:
                parent = routes if c == centre else spec
                require(scenes[k] == parent["scenes"][k], "Changed old scene")
        protocol = dict(
            native=sha(BINARY),
            cases=new,
            arms=ARMS,
            seeds=ev.SEEDS,
            replay=replay,
            scenes=scenes,
            rule="Keep full advance unless last >=14 ms, trimmed range >=6 ms AND at least two holds in the last four ticks. No receiver change.",
            scope="Post hoc on Bridge fresh and Pulse centre, candidates frozen before testing five other courses.",
            sources=frozen,
        )
        receipt = b.BASE / "conditional.json"
        if receipt.exists():
            import json

            require(
                ev.read(receipt) == json.loads(json.dumps(protocol)),
                "Conditional trial changed",
            )
        else:
            write_json(receipt, protocol)
        print("Conditional design", sha(receipt), flush=True)

        def trial(key):
            c, arm, s = key
            actor = arm + "_" + s
            with TemporaryDirectory(dir=root) as name:
                dst = Path(name)
                (dst / actor).mkdir()
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(build, dst, actor, c, schedule, scenes)
                return metrics(dst, v, arm)

        historical = list(
            pool.map(trial, [(c, "brtail", s) for c in replay for s in ev.SEEDS])
        )
        print("Historical", len(historical), flush=True)
        rows = list(
            pool.map(trial, [(c, a, s) for c in new for a in ARMS for s in ev.SEEDS])
        )
        for name, digest in frozen.items():
            check(Path(name), digest)
        check(BINARY, protocol["native"])
        write_json(
            b.OUT / "conditional.json",
            dict(
                protocol=protocol,
                protocol_sha256=sha(receipt),
                rows=rows,
                historical=historical,
            ),
        )
        print(
            [
                (
                    a,
                    sum(r["passed"] for r in rows if r["actor"].startswith(a + "_")),
                    sum(r["fall"] for r in rows if r["actor"].startswith(a + "_")),
                )
                for a in ARMS
            ]
        )


if __name__ == "__main__":
    main()
