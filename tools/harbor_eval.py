"""Run Harbor's route holdout and a disturbance repeat on five known geometries."""

import argparse
from pathlib import Path
from tools import confluence_review as cr, eval_confluence as ec, bridge_review as br
from tools.harbor_forced import OUT, collect
from tools.eval_bridge import sha, check, require, write_json, ev

ROOT = Path("/tmp/g1_harbor")
BIN = (
    ROOT
    / "plan/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_harbor_sim"
)
NOVEL = [
    (220, 104, 81),
    (229, -108, 80),
    (241, 98, 82),
    (248, 100, 82),
    (256, -109, 79),
    (266, 112, 80),
]
REPEAT = [(246, 99, 82), (250, 99, 82), (219, -103, 81), (242, 91, 82), (249, 101, 82)]
PANELS = ["counter", "routes", "rest"]


def designs():
    old = [c for tag in ec.HIST for c in br.read(tag)["protocol"]["cases"]]
    for path in Path("runs").glob("g1_*/eval/matrix.json"):
        doc = ev.read(path)
        cs = doc.get("protocol", {}).get("cases", [])
        if isinstance(cs, list):
            old.extend(c for c in cs if isinstance(c, dict))
    templates = list(cr.read("routes")["protocol"]["cases"].values())
    old.extend(templates)
    targets = []
    for block, routes, offset in [("novel", NOVEL, 982031), ("repeat", REPEAT, 982041)]:
        for i, (width, shift, speed) in enumerate(routes):
            course = f"gap{width}_offset{shift}"
            seed = offset + i
            if block == "novel":
                require(
                    all(c.get("course") != course for c in old),
                    "Route overlap " + course,
                )
            require(all(c.get("seed") != seed for c in old), "Disturbance overlap")
            for g in (
                ["fixed", "early", "jitter", "stress"]
                if block == "novel"
                else ["jitter", "stress"]
            ):
                src = [c for c in templates if c["group"] == g][i]
                flags = list(src["flags"])
                flags[flags.index("--seed") + 1] = str(seed)
                name = f"{course}_v{speed}_{g}" + (
                    "" if block == "novel" else f"_r{seed}"
                )
                c = dict(
                    src,
                    case=name,
                    course=course,
                    width_mm=width,
                    offset_mm=shift,
                    speed_cm_s=speed,
                    seed=seed,
                    flags=flags,
                )
                targets.extend((c, s) for s in ev.SEEDS)
    return targets


def historic():
    targets = []
    for tag in PANELS:
        p = cr.read(tag)["protocol"]
        targets.extend((p["cases"][k], s) for k, s in p["pairs"])
    return targets


def run(part, jobs):
    paired = part == "paired"
    binary = ec.BIN if paired else BIN
    arms = ["cfbase", "cfzero"] if paired else ["hbrisk"]
    targets = historic() if part == "replay" else designs()
    require(len(targets) == (201 if part == "replay" else 68), "Incomplete panel")
    paths = [Path("tools/harbor_forced.py"), Path("tools/harbor_eval.py")]
    paths.extend(ec.OUT / (n + ".json") for n in PANELS)
    if not paired:
        paths.extend(p for p in Path("tools/harbor_plan").glob("*.*") if p.is_file())
        paths.extend([OUT / "model.json", Path("tools/harbor_risk.py")])
    inputs = {**ec.sources(), **{p.as_posix(): sha(p) for p in paths}}
    protocol = dict(
        part=part,
        native=sha(binary),
        sources=inputs,
        arms=arms,
        contract=ec.CONTRACT[
            ec.CONTRACT.index("No new") : ec.CONTRACT.index("Secondary")
        ].strip(),
        pairs=[[c["case"], s] for c, s in targets],
        cases={c["case"]: c for c, s in targets},
    )
    ROOT.mkdir(exist_ok=True)
    receipt = ROOT / (part + "-protocol-v3.json")
    if receipt.exists():
        require(ev.read(receipt) == protocol, "Changed protocol")
    else:
        write_json(receipt, protocol)
    print("Locked", part, sha(receipt), flush=True)
    rows, scenes = collect(binary, targets, arms, jobs)
    check(binary, protocol["native"])
    br.verify_sources(inputs)
    OUT.mkdir(exist_ok=True)
    write_json(
        OUT / (part + ".json"),
        dict(protocol=protocol, protocol_sha256=sha(receipt), scenes=scenes, rows=rows),
    )
    print("Complete", part, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("paired", "replay", "risk"))
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    run(args.part, args.jobs)
