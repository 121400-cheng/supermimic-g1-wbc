"""G1 Bridge. Matched fixed-clock trials with a causal echo of installed packets."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools import eval_pulse as ep
from tools.eval_pulse import ev, ac, check, require, sha, write_json
from tools.bridge_rt.overlay import FIELDS

BASE = Path("/tmp/g1_bridge")
BIN = (
    BASE
    / "build/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_bridge_sim"
)
OUT = Path("review/g1-bridge")
CENTRE = "gap246_offset99_v82_jitter"
ROUTES = (
    (219, -103, 81),
    (234, 109, 80),
    (247, -96, 82),
    (258, 103, 79),
    (266, -111, 80),
)
# Same drive, noise, timing and policy seed for the first five channels.
LINKS = {
    "primary": (8, 0),
    "fixed": (12, 0),
    "light": (12, 2),
    "early": (8, 4),
    "jitter": (12, 4),
    "dynamic": (8, 0),
    "stress": (12, 4),
}
ARMS = ("defer", "pulse", "brtrim", "brdrive", "brmix", "bridge")
EXTRA = ("brgate", "brcap")
CONTRACT = {
    "echo_ms": 8,
    "window_ms": 32,
    "tick_ms": 2,
    "wait_ms": 6,
    "candidate": "brtrim",
    "baseline": "pulse",
    "reference": "defer",
    "gate": "No new falls or stops, lost passes or clean passes, or increased mean paired 160 ms error or total >0.95 Nm steps against either control. Require valid pairs.",
    "unit": "Each course is a cluster. Both policy seeds share a transport seed.",
}


def holdout(previous, routes, grid):
    seen = list(previous) + routes + grid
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
        "cadence",
        "pivot",
        "rebound",
        "relay",
    ):
        f = Path(f"runs/g1_{name}/eval/matrix.json")
        if f.exists():
            seen.extend(ev.read(f)["protocol"]["cases"])
    for h in (
        "g1-pact/release",
        "g1-pact/challenge",
        "g1-strata/arrival",
        "g1-tempo/dose",
        "g1-landing/choice",
    ):
        doc = ev.read(Path(f"review/{h}.json"))
        seen.extend(doc.get("protocol", {}).get("cases", []))
        seen.extend(doc.get("rows", []))
    result = []
    for i, (width, offset, speed) in enumerate(ROUTES):
        course = f"gap{width}_offset{offset}"
        seed = 821401 + i
        require(
            not any(
                r.get("course") == course
                or r.get("seed") == seed
                or r.get("case", "").startswith(course + "_")
                for r in seen
            ),
            "Collision " + course,
        )
        for group, (delay, jitter) in LINKS.items():
            template = group if group in ("dynamic", "stress") else "primary"
            row = [r for r in routes if r["group"] == template][i]
            flags = list(row["flags"])
            for key, value in (
                ("--seed", seed),
                ("--actuator-ms", delay),
                ("--jitter-ms", jitter),
            ):
                flags[flags.index(key) + 1] = str(value)
            result.append(
                dict(
                    row,
                    case=f"{course}_v{speed}_{group}",
                    course=course,
                    width_mm=width,
                    offset_mm=offset,
                    speed_cm_s=speed,
                    group=group,
                    flags=flags,
                    seed=seed,
                )
            )
    return result


def replay_choice(arm, age, packet, t):
    # Independent offline implementation. Sixteen intervals need 17 stamps.
    seq = packet[t - 20 : t - 3].astype(int) if t >= 20 else np.empty(0)
    elapsed = age[t - 20 : t - 3]
    good = (
        len(seq) == 17
        and np.all(seq > 0)
        and np.all(np.diff(seq) >= 0)
        and np.all((elapsed >= 0) & (elapsed <= 24))
        and np.array_equal(elapsed, 2 * (np.arange(t - 20, t - 3) + 1 - seq))
    )
    if good:
        lo, hi = sorted(elapsed[1:])[1::13]
        holds = np.diff(seq) == 0
        summary = [
            int(lo),
            int(hi),
            int(holds.sum()),
            int(holds[-4:].sum()),
            int(elapsed[-1]),
        ]
    else:
        summary = [-1, -1, 0, 0, -1]
    lo, hi, count, recent, last = summary
    w = hi - lo
    burst = w >= 6 and count >= 4 and (recent >= 2 or last >= hi)
    choices = {"defer": (0, 0, 0), "pulse": (6, 1, 0), "brdrive": (6, 1, 1)}
    if arm in choices:
        return summary, choices[arm]
    if not good:
        return summary, (0, 0, 0)
    lead = max(0, 6 - w)
    return summary, {
        "brtrim": (lead, 1, 0),
        "brgate": (6, int(not burst), 0),
        "brcap": (min(6, max(0, 20 - hi)), 1, 0),
        "bridge": (lead, int(not burst), 0),
        "brmix": (lead, 1, int(w > 0)),
        "brworker": (lead, 1, 0),
    }[arm]


def first_true(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def score(dst, v, arm, focus):
    extra = FIELDS + "lag_ms mismatch wallMs".split()
    d = ac.columns(
        (dst / v["diag"]).read_bytes(), list(dict.fromkeys(ac.DIAG + ep.FIELDS + extra))
    )
    fields = [
        "left_support_fz",
        "right_support_fz",
        "left_wall",
        "right_wall",
        "pelvis_tilt_deg",
        "x",
    ]
    o = ac.columns((dst / v["csv"]).read_bytes(), list(dict.fromkeys(ac.OBS + fields)))
    pose = np.fromfile(dst / v["pose"], "<f8").reshape(-1, 37)
    post, read, start = (d[k] > 0 for k in ("planPost", "planRead", "planAdmit"))
    depth = np.cumsum(post.astype(int) - read)
    require(
        np.array_equal(d["tick"], np.arange(v["ticks"]))
        and np.all((depth >= 0) & (depth <= 1))
        and np.array_equal(start, (d["stage"] > 0) & (d["elapsed"] == 0))
        and np.array_equal(read, start | (d["planDrop"] > 0))
        and not np.any(start & ((d["planDrop"] != 0) | (d["mismatch"] != 0)))
        and np.all(d["planAge"][start] == 6),
        "Mailbox or admission error",
    )
    requests = []
    reads = np.flatnonzero(read)
    for j, i in enumerate(np.flatnonzero(post)):
        ack, action = replay_choice(arm, d["arrival_ms"], d["packet"], int(i))
        lead, feedback, alt = action
        require(
            ack == [int(d[k][i]) for k in FIELDS[:5]]
            and (d["planLead"][i], d["useFeedback"][i], d["useAlternate"][i])
            == (min(20 - d["lag_ms"][i], lead), feedback, alt),
            "Incorrect ACK action",
        )
        k = reads[j] if j < len(reads) else None
        if k is not None:
            require(k >= i and d["planAge"][k] == 2 * (k - i), "Stale request")
            if start[k]:
                require(
                    d["leg"][k] == d["adaptive"][i]
                    and d["feedbackOn"][k] == feedback
                    and d["activeAlternate"][k] == alt,
                    "Broken latch",
                )
                d["eta"][k] = d["eta"][i] - 6
        requests.append(
            dict(
                tick=int(i),
                ack=ack,
                lead=int(d["planLead"][i]),
                feedback=feedback,
                alt=alt,
                drop=None if k is None else int(d["planDrop"][k]),
            )
        )
    ongoing = np.flatnonzero((d["stage"] > 0) & ~start)
    for f in ("feedbackOn", "activeAlternate"):
        require(np.all(d[f][ongoing] == d[f][ongoing - 1]), "Switched during swing")
    link = ac.pc.link(o, d, "fusion")
    track = ac.tracking(d, pose, start)
    row = {
        k: v[k]
        for k in (
            "case",
            "actor",
            "group",
            "passed",
            "fall",
            "clean_pass",
            "stop",
            "ticks",
            "wall",
            "pit",
            "end_x_m",
            *ev.HASHES.values(),
        )
    }
    row.update(
        {
            k: link[k]
            for k in (
                "above950",
                "after_max",
                "rx_ticks",
                "reclip",
                "forced600",
                "avoidable600",
            )
        }
    )
    row.update(requests=requests, plans=int(start.sum()), **track)
    if focus:
        # Keep the complete native lineages separately. Ground truth is only used here.
        fz = np.stack([o["left_support_fz"], o["right_support_fz"]], axis=1)
        wall = np.flatnonzero(o["left_wall"] + o["right_wall"])
        row["wall_ms"] = int(2 * (wall[0] + 1)) if len(wall) else None
        row["windows"] = []
        for k in np.flatnonzero(start):
            i = int(k)
            side = int(d["leg"][i])
            force = fz[i : i + 200]
            touch = (force[:, side] >= 40) & (force[:, 1 - side] < 40)
            transfers = (
                first_true(
                    np.convolve(touch.astype(int), np.ones(5), mode="valid") == 5
                )
                if len(touch) >= 5
                else None
            )
            row["windows"].append(
                dict(
                    tick=i,
                    side=side,
                    rise_ms=float(d["rise"][i]),
                    impulse_ns=(force.sum(0) * 0.002).round(4).tolist(),
                    n=len(force),
                    support_only_ms=None if transfers is None else (transfers + 1) * 2,
                )
            )
        series = np.column_stack(
            [d[k] for k in ("cmdK", "out_k")]
            + [fz[:, 0], fz[:, 1], o["x"], o["pelvis_tilt_deg"]]
        )
        return row, series
    return row, None


def source_files():
    return [
        Path(__file__),
        *sorted(Path("tools/bridge_rt").glob("*.*")),
        *sorted(Path("tools/bridge_drive").glob("*.hpp")),
        *sorted(Path("tools/pulse_guard").glob("*.*")),
        *sorted(Path("tools/pulse_rt").glob("*.*")),
        ep.REVIEW / "routes.json",
        ep.REVIEW / "async.json",
        ep.REVIEW / "local.json",
    ]


def prepare(root, suite):
    previous, _ = ep.prepare(root)
    parent = ev.read(ep.REVIEW / "routes.json")
    grid = ev.read(ep.REVIEW / "local.json")
    routes = parent["protocol"]["cases"]
    old = previous["protocol"]["cases"]
    if suite == "fresh":
        cases = holdout(old, routes, grid["protocol"]["cases"])
        arms = ARMS
    elif suite == "old":
        cases = old
        arms = ("pulse", "brtrim", "brmix")
        parent = ev.read(ep.REVIEW / "async.json")
    elif suite == "near":
        cases = [
            c
            for c in grid["protocol"]["cases"]
            if c["group"] == "jitter" and c["course"] != "gap246_offset99"
        ]
        arms = ("pulse", "brtrim", "brmix", "defer")
        parent = grid
    else:
        cases = (
            routes if suite == "repeat" else [c for c in routes if c["case"] == CENTRE]
        )
        arms = ARMS + EXTRA
    scenes = {}
    for c in cases:
        key = c["course"]
        if key not in scenes:
            if suite == "old":
                scenes[key] = previous["scenes"][key]
            else:
                dest = root / (key + ".mjb")
                gaps = ev.pv.old.relay.prior.step.new_scene(dest, c)
                scenes[key] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(dest))
                if suite != "fresh":
                    require(
                        scenes[key] == parent["protocol"]["scenes"][key],
                        "Geometry changed",
                    )
        if suite != "old":
            ev.pv.old.relay.prior.stride.old.validate_geometry(c, scenes[key]["gaps_m"])
    return cases, scenes, arms, {(r["actor"], r["case"]): r for r in parent["rows"]}


def run(suite, jobs):
    native = sha(BIN)
    sources = {str(f): sha(f) for f in source_files()}
    timings = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="bridge-", dir="/dev/shm") as td,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(td)
        cases, scenes, arms, previous = prepare(root, suite)
        build = root / "native"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(BIN)
        files = [
            p for p in root.iterdir() if p.is_file() and p.suffix in (".txt", ".onnx")
        ]
        protocol = dict(
            cases=cases,
            scenes=scenes,
            arms=list(arms),
            seeds=list(ev.SEEDS),
            contract=CONTRACT,
            source=sources,
            native=native,
            suite=suite,
            summary=ep.SUMMARY,
        )
        receipt = BASE / (suite + ".json")
        if suite != "smoke":
            if receipt.exists():
                require(
                    ev.read(receipt) == protocol, "Use a fresh experiment directory"
                )
            else:
                write_json(receipt, protocol)
            print("Sealed", suite, sha(receipt), len(cases), flush=True)

        def trial(pair):
            c, seed, arm = pair
            actor = arm + "_" + seed
            with TemporaryDirectory(dir=root) as folder:
                dst = Path(folder)
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                (dst / actor).mkdir()
                v = ev.sim.execute(build, dst, actor, c, timings, scenes)
                r, x = score(dst, v, arm, c["case"] == CENTRE and seed == "s1")
                if suite != "fresh" and arm in ("pulse", "defer"):
                    base = previous[actor, c["case"]]
                    require(
                        all(v[k] == base[k] for k in ep.PHYSICAL),
                        "Physical mismatch " + actor + c["case"],
                    )
                    r["parity"] = True
                return r, x

        rows = []
        traces = {}
        for group in dict.fromkeys(c["group"] for c in cases):
            keys = [
                (c, s, a)
                for c in cases
                if c["group"] == group
                for s in ev.SEEDS
                for a in arms
            ]
            for r, x in pool.map(trial, keys):
                rows.append(r)
                if x is not None:
                    traces[r["actor"][:-3]] = x
            check(BIN, native)
            print(
                group,
                len(rows),
                [
                    (
                        arm,
                        sum(
                            i["passed"]
                            for i in rows
                            if i["group"] == group and i["actor"][:-3] == arm
                        ),
                        sum(
                            i["fall"]
                            for i in rows
                            if i["group"] == group and i["actor"][:-3] == arm
                        ),
                    )
                    for arm in arms
                ],
                flush=True,
            )
        if traces:
            for row in rows:
                if "windows" not in row:
                    continue
                x = traces[row["actor"][:-3]]
                y = traces["pulse"]
                n = min(len(x), len(y))
                onset = [
                    first_true(col)
                    for col in (
                        np.abs(x[:n] - y[:n])
                        > np.array([1e-7, 1e-7, 25, 25, 0.01, 1.0])
                    ).T
                ]
                row["delta_ms"] = [
                    None if i is None else 2 * (i + int(k >= 2))
                    for k, i in enumerate(onset)
                ]
                row["series"] = x[800 : min(len(x), 2251) : 5].round(5).tolist()
        for name, digest in sources.items():
            check(Path(name), digest)
        if suite != "smoke":
            require(ev.read(receipt) == protocol, "Protocol changed")
            OUT.mkdir(parents=True, exist_ok=True)
            write_json(
                OUT / (suite + ".json"),
                dict(protocol=protocol, protocol_sha256=sha(receipt), rows=rows),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("suite", choices=("smoke", "repeat", "fresh", "near", "old"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.suite, args.jobs)
