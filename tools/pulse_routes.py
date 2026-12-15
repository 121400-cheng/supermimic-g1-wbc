"""Four frozen controls on new scenes. Save matched onset traces, no terrain tuning."""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from tools import eval_pulse as ep
from tools.eval_pulse import ev, ac, check, require, sha, write_json

ROUTES = (
    (217, 101, 81),
    (233, -112, 80),
    (246, 99, 82),
    (257, -110, 79),
    (267, 116, 80),
)
ARMS = ("mirror", "defer", "advance", "pulse")


def cases(previous):
    used = list(previous)
    for name in (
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
    ):
        f = Path("runs/g1_" + name + "/eval/matrix.json")
        if f.exists():
            used.extend(ev.read(f)["protocol"]["cases"])
    for name in (
        "g1-pact/release",
        "g1-pact/challenge",
        "g1-strata/arrival",
        "g1-tempo/dose",
        "g1-landing/choice",
    ):
        f = ev.read(Path("review/" + name + ".json"))
        used.extend(f.get("protocol", {}).get("cases", []))
        used.extend(f.get("rows", []))
    result = []
    for i, (width, offset, speed) in enumerate(ROUTES):
        name = f"gap{width}_offset{offset}"
        seed = 708509 + i
        require(
            not any(
                c.get("course") == name
                or c.get("case", "").startswith(name + "_")
                or c.get("seed") == seed
                for c in used
            ),
            "Route collision",
        )
        for c in previous[13 + 5 * i : 18 + 5 * i]:
            flags = list(c["flags"])
            flags[flags.index("--seed") + 1] = str(seed)
            result.append(
                dict(
                    c,
                    case=f"{name}_v{speed}_{c['group']}",
                    course=name,
                    width_mm=width,
                    offset_mm=offset,
                    speed_cm_s=speed,
                    seed=seed,
                    flags=flags,
                )
            )
    require(len({c["case"] for c in result}) == 25, "Wrong size")
    return result


def timeline(dst, v):
    d = ac.columns(
        (dst / v["diag"]).read_bytes(),
        "planPost planAdmit planDrop receiving leg packet installedK out_k".split(),
    )
    obs = ac.columns(
        (dst / v["csv"]).read_bytes(), "left_support_fz right_support_fz".split()
    )
    pose = np.fromfile(dst / v["pose"], "<f8").reshape(-1, 37)
    marks = np.flatnonzero(d["planPost"])
    if not len(marks):
        return None
    begin = int(marks[0])
    rows = []
    for t in range(begin, min(begin + 121, v["ticks"])):
        src = int(d["packet"][t]) - 1
        j = int(d["leg"][src]) if d["receiving"][t] else -1
        rows.append(
            [
                int(d["planAdmit"][t]),
                int(d["planDrop"][t]),
                round(float(obs["left_support_fz"][t]), 1),
                round(float(obs["right_support_fz"][t]), 1),
                j,
                round(float(d["installedK"][t]), 4) if j >= 0 else None,
                round(float(pose[t + 1, 11 + 6 * j]), 4) if j >= 0 else None,
                round(float(d["out_k"][t]), 4) if j >= 0 else None,
            ]
        )
    return dict(start_ms=2 * begin, data=rows)


def run():
    binary = ep.RUNNER / "g1_pulse_sim"
    native = sha(binary)
    schedule = ev.pv.old.timings()
    with (
        tempfile.TemporaryDirectory(prefix="pulse-new-", dir="/dev/shm") as name,
        ThreadPoolExecutor(6) as pool,
    ):
        root = Path(name)
        old, _ = ep.prepare(root)
        matrix = cases(old["protocol"]["cases"])
        scenes = {}
        for c in matrix:
            k = c["course"]
            if k not in scenes:
                dest = root / (k + ".mjb")
                g = ev.pv.old.relay.prior.step.new_scene(dest, c)
                scenes[k] = dict(gaps_m=[list(x) for x in g], sha256=sha(dest))
            ev.pv.old.relay.prior.stride.old.validate_geometry(c, scenes[k]["gaps_m"])
        protocol = dict(
            native=native,
            source=sha(Path(__file__)),
            cases=matrix,
            scenes=scenes,
            arms=list(ARMS),
            gates="No extra falls, stops or lost passes, no loss of clean completions or paired 160ms RMSE. Check each against mirror and defer.",
        )
        frozen = ep.ROOT / "routes.json"
        if frozen.exists():
            require(ev.read(frozen) == protocol, "Frozen matrix changed")
        else:
            write_json(frozen, protocol)
        print("New scenes sealed", sha(frozen), flush=True)
        files = [f for f in root.iterdir() if f.is_file()]

        def trial(key):
            c, s, arm = key
            actor = arm + "_" + s
            with tempfile.TemporaryDirectory(dir=root) as td:
                dst = Path(td)
                for f in files:
                    (dst / f.name).symlink_to(f)
                (dst / actor).mkdir()
                v = ev.sim.execute(root, dst, actor, c, schedule, scenes)
                row = ep.metrics(dst, v, arm)
                row["trace"] = timeline(dst, v)
                return row

        rows = []
        for group in ev.GROUPS:
            keys = [
                (c, s, arm)
                for c in matrix
                if c["group"] == group
                for s in ev.SEEDS
                for arm in ARMS
            ]
            rows.extend(pool.map(trial, keys))
            check(binary, native)
            check(Path(__file__), protocol["source"])
            print(group, len(rows), flush=True)
        require(len(rows) == 200, "Coverage")
        write_json(
            ep.REVIEW / "routes.json",
            dict(protocol=protocol, rows=rows, protocol_sha256=sha(frozen)),
        )


if __name__ == "__main__":
    run()
