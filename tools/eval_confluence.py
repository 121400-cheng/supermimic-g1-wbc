"""Paired SIL of joint link and floating-base planning hypotheses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tools import bridge_review as br, eval_bridge as b
from tools.eval_bridge import ev, ep, ac, sha, check, require, write_json
from tools.confluence_rt.overlay import AUDIT

ROOT = Path("/tmp/g1_confluence")
BIN = (
    ROOT
    / "combined/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_confluence_sim"
)
OUT = Path("review/g1-confluence")
ARMS = ("cfbase", "cfzero", "cfhalf", "cfnom", "cfjoint", "cfdrive", "cfboth")
ROUTES = (
    (217, 102, 81),
    (232, -106, 80),
    (243, 97, 82),
    (249, 101, 82),
    (257, -107, 79),
    (267, 110, 80),
)
HIST = ("old", "near", "repeat", "fresh", "conditional", "jitter")
CONTRACT = "Primary cfjoint vs cfbase. No new fall, stop or lost pass/clean pass. No higher paired 160 ms mean RMSE, no more >0.95 Nm jumps. Check each cohort separately. Secondary cfdrive vs cfbase and cfboth vs cfjoint."


def designs(suite):
    plans = {n: br.read(n)["protocol"] for n in HIST}
    cases = {c["case"]: c for p in plans.values() for c in p["cases"]}
    targets = []
    known = {}
    if suite in ("smoke", "counter"):
        for tag in ("phase", "jitter"):
            for r in br.read(tag)["rows"]:
                if r["actor"].startswith("pulse_"):
                    c = cases[r["case"]]
                    k = (r["case"], r["actor"][-2:])
                    if suite == "smoke" and k not in [
                        (b.CENTRE, "s1"),
                        ("gap250_offset99_v82_jitter", "s1"),
                    ]:
                        continue
                    known[k] = r
                    targets.append((c, k[1]))
    elif suite == "routes":
        old = {c["course"] for c in cases.values()}
        seeds = {c["seed"] for c in cases.values()}
        for name in (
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
            f = (
                ev.ROOT / "matrix.json"
                if name == "accord"
                else Path(f"runs/g1_{name}/eval/matrix.json")
            )
            if f.exists():
                for c in ev.read(f)["protocol"]["cases"]:
                    old.add(c["course"])
                    seeds.add(c["seed"])
        for i, (width, offset, speed) in enumerate(ROUTES):
            course = f"gap{width}_offset{offset}"
            seed = 966321 + i
            require(
                course not in old and seed not in seeds, "Historical overlap: " + course
            )
            for group in ("fixed", "early", "jitter", "stress"):
                c = [c for c in plans["fresh"]["cases"] if c["group"] == group][i % 5]
                flags = list(c["flags"])
                flags[flags.index("--seed") + 1] = str(seed)
                case = dict(
                    c,
                    case=f"{course}_v{speed}_{group}",
                    course=course,
                    width_mm=width,
                    offset_mm=offset,
                    speed_cm_s=speed,
                    seed=seed,
                    flags=flags,
                )
                targets.extend((case, s) for s in ev.SEEDS)
    else:
        blocked = {br.key(r) for r in br.read("phase")["rows"]}
        for name in HIST[:-1]:
            for r in br.read(name)["rows"]:
                if not r["actor"].startswith("pulse_") or br.key(r) in blocked:
                    continue
                if not r["requests"]:
                    continue
                lo, hi, h, _, _ = r["requests"][0]["ack"]
                if hi - lo < 4 or h < 2:
                    continue
                k = r["case"], r["actor"][-2:]
                known[k] = r
                targets.append((cases[k[0]], k[1]))
    return targets, known


def metrics(dst, v, arm):
    row = ep.metrics(dst, v, "pulse")
    f = [
        "planPost",
        "planRead",
        "mismatch",
        "planAdmit",
        "packet",
        "arrival_ms",
        "lag_ms",
        "eta",
        "adaptive",
        "planDrop",
        "stage",
        "activeAlternate",
        "useAlternate",
        "useFeedback",
    ]
    d = ac.columns(
        (dst / v["diag"]).read_bytes(), list(dict.fromkeys(f + b.FIELDS + list(AUDIT)))
    )
    alt = arm in ("cfdrive", "cfboth")
    require(
        not np.any(d["mismatch"] * d["planAdmit"])
        and np.all(d["activeAlternate"][d["stage"] > 0] == alt),
        "Mismatched plan or receiver",
    )
    reads = np.flatnonzero(d["planRead"])
    requests = []
    for j, t in enumerate(np.flatnonzero(d["planPost"])):
        ack, _ = b.replay_choice("pulse", d["arrival_ms"], d["packet"], int(t))
        require(
            ack == [int(d[k][t]) for k in b.FIELDS[:5]]
            and ack[0] >= 0
            and d["useFeedback"][t]
            and d["useAlternate"][t] == alt,
            "Feedback echo",
        )
        require(j < len(reads) and reads[j] == t + 3, "Unpaired plan")
        end = reads[j]
        requests.append(
            dict(
                tick=int(t),
                ack=ack,
                bus=float(d["lag_ms"][t]),
                eta=float(d["eta"][t]),
                side=int(d["adaptive"][t]),
                lead=int(d["cfLead"][end]),
                drop=int(d["planDrop"][end]),
            )
        )
        if j == 0:
            row["preview"] = {k: float(d[k][end]) for k in AUDIT}
    row["requests"] = requests
    if requests and requests[0]["drop"] == 0:
        start = int(reads[0])
        keys = "left_support_fz right_support_fz left_wall right_wall pelvis_tilt_deg x y".split()
        truth = ac.columns((dst / v["csv"]).read_bytes(), keys)
        ref = start - 3

        def measure(ms):
            end = ref + ms // 2
            if end > v["ticks"]:
                return None
            a, bside = (truth[k][ref:end] for k in keys[:2])
            return dict(
                impulse=[round(float(0.002 * s.sum()), 5) for s in (a, bside)],
                pair_ms=int(2 * ((a > 60) & (bside > 60)).sum()),
                tilt=float(np.max(truth["pelvis_tilt_deg"][ref:end])),
                dx=float(truth["x"][end - 1] - truth["x"][ref - 1]),
                dy=float(truth["y"][end - 1] - truth["y"][ref - 1]),
                wall=any(bool(np.any(truth[k][ref:end])) for k in keys[2:4]),
            )

        row["post"] = {str(ms): measure(ms) for ms in (200, 800)}
    return row


def sources():
    paths = [
        Path("tools/eval_confluence.py"),
        Path("tools/confluence_drive/link.hpp"),
        *Path("tools/confluence_rt").glob("*.*"),
        *(b.OUT / (n + ".json") for n in (*HIST, "phase")),
    ]
    return {p.as_posix(): sha(p) for p in paths if p.is_file()}


def prepare(root, targets):
    ep.prepare(root)
    build = root / "runner"
    build.mkdir()
    (build / "g1_span_sim").symlink_to(BIN)
    files = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]
    old = {
        k: s for name in HIST for k, s in br.read(name)["protocol"]["scenes"].items()
    }
    scenes = {}
    for c, _ in targets:
        k = c["course"]
        if k in scenes:
            continue
        file = root / (k + ".mjb")
        if not file.exists():
            g = ev.pv.old.relay.prior.step.new_scene(file, c)
            scenes[k] = dict(gaps_m=[list(x) for x in g], sha256=sha(file))
        else:
            scenes[k] = old[k]
        if k in old:
            require(scenes[k] == old[k], "Changed scene " + k)
        check(file, scenes[k]["sha256"])
        ev.pv.old.relay.prior.stride.old.validate_geometry(c, scenes[k]["gaps_m"])
    return build, files, scenes


def run(suite, jobs):
    targets, known = designs(suite)
    arms = ARMS if suite != "rest" else ("cfjoint", "cfdrive", "cfboth")
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="confluence-") as work,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(work)
        build, files, scenes = prepare(root, targets)
        protocol = dict(
            native=sha(BIN),
            sources=sources(),
            arms=list(arms),
            scenes=scenes,
            contract=CONTRACT,
            suite=suite,
            cases={c["case"]: c for c, s in targets},
            pairs=[[c["case"], s] for c, s in targets],
        )
        receipt = ROOT / (suite + ".json")
        if suite != "smoke":
            if receipt.exists():
                require(ev.read(receipt) == protocol, "Protocol changed")
            else:
                write_json(receipt, protocol)
        print("Fixed", suite, len(targets), len(arms), flush=True)

        def trial(job):
            case, seed, arm = job
            actor = arm + "_" + seed
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in files + [root / (case["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(build, dst, actor, case, schedule, scenes)
                r = metrics(dst, v, arm)
                if arm == "cfbase" and known:
                    prior = known[case["case"], seed]
                    require(all(r[k] == prior[k] for k in ep.PHYSICAL), "Pulse drift")
                return r

        rows = []
        for i, r in enumerate(
            pool.map(trial, [(c, s, a) for c, s in targets for a in arms]), 1
        ):
            rows.append(r)
            if i % 40 == 0:
                print("Done", suite, i, flush=True)
            if suite == "smoke":
                print(
                    r["case"],
                    r["actor"],
                    r["passed"],
                    r["fall"],
                    {
                        k: r["preview"][k]
                        for k in (
                            "cfSignature",
                            "cfLead",
                            "cfMean",
                            "cfLoss",
                            "referencesupport",
                            "referenceedge",
                            "reference1clearance",
                        )
                    },
                )
        check(BIN, protocol["native"])
        br.verify_sources(protocol["sources"])
        if suite != "smoke":
            OUT.mkdir(parents=True, exist_ok=True)
            write_json(
                OUT / (suite + ".json"),
                dict(protocol=protocol, protocol_sha256=sha(receipt), rows=rows),
            )
        print(
            suite,
            [
                (
                    k,
                    sum(r["passed"] for r in v.values()),
                    sum(r["fall"] for r in v.values()),
                    sum(r["above950"] for r in v.values()),
                )
                for k, v in br.group(rows).items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("smoke", "counter", "routes", "rest"))
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    run(args.suite, args.jobs)
