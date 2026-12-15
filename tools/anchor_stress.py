"""Anchor follow-up. Cross a queued plant with actuator delay not declared to the controller."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from tools import eval_anchor as ev, eval_span as native, span_edge as ledger
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

ARMS = ("confirm", "queue", "orient", "anchor")
LINKS = {"jitter": (12, 4), "late": (12, 0), "slow": (16, 0)}
OUTPUT = ev.REVIEW / "stress.json"


def definition(sample, arm, link):
    require(
        arm in ARMS
        and sample["group"] == "both"
        and sample["dynamic"]
        and sample["timed"]
        and sample["budget_ms"] == 8,
        "Incorrect queue",
    )
    transport, spread = LINKS[link]
    flags = sample["flags"].copy()
    flags[flags.index("--actuator-ms") + 1] = str(transport)
    flags[flags.index("--jitter-ms") + 1] = str(spread)
    return dict(sample, flags=flags)


def measure(folder, r, arm, link):
    tr = ledger.load_trial(folder, r)
    d = tr["d"]
    info = ledger.toe.columns(
        (folder / r["diag"]).read_bytes(),
        ("actuator_ms", "used_ms", "lag_ms", "gate", "use_warm", "stance", "waist"),
    )
    bus = info["actuator_ms"]
    require(
        np.all(bus == r["budget_ms"])
        and np.all(info["used_ms"] >= bus)
        and np.all(info["used_ms"] <= 20)
        and (arm in ev.LAG or np.array_equal(info["used_ms"], bus))
        and np.max(d["bias"]) <= ev.SCREEN["max_bias_rad"]
        and np.max(d["ff"]) <= ev.SCREEN["max_ff_nm"]
        and np.max(info["stance"]) <= ev.SCREEN["max_stance_rad"]
        and np.max(info["waist"]) <= ev.SCREEN["max_waist_rad"],
        "Unexpected authority",
    )
    starts = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
    sent, good = tr["sent"], tr["good"]
    installs = np.full(r["ticks"], -1, dtype=int)
    if len(sent):
        new = np.r_[True, sent[1:] != sent[:-1]]
        installs[sent[new]] = good[new]
    active = (d["bias"] > 0) | (d["ff"] > 0)
    valid = active & (installs >= 0)
    delay = 2 * (installs[valid] - np.flatnonzero(valid))
    nominal = np.abs(delay - bus[valid])
    locked = np.abs(delay - info["used_ms"][valid])
    return dict(
        arm=arm,
        link=link,
        case=r["case"],
        seed=r["actor"][-2:],
        **{
            k: r[k]
            for k in (
                "ticks",
                "passed",
                "fall",
                "clean_pass",
                "stop",
                "wall",
                *ev.HASHES.values(),
            )
        },
        starts=len(starts),
        adjusted=int((info["used_ms"][starts] > bus[starts]).sum()),
        sent=int(active.sum()),
        received=int(valid.sum()),
        absolute_ms=float(locked.sum()),
        nominal_ms=float(nominal.sum()),
        budget=r["budget_ms"],
    )


def aggregate(rows):
    cases = {c["case"] for c in ev.matrix() if c["group"] == "both"}
    table = {(r["arm"], r["link"], r["case"], r["seed"]): r for r in rows}
    require(
        len(rows) == len(table) == 120
        and set(table)
        == {(a, g, c, s) for a in ARMS for g in LINKS for c in cases for s in ev.SEEDS},
        "Incomplete delay matrix",
    )
    require(
        all(
            0 <= r["received"] <= r["sent"] <= r["ticks"]
            and 0 <= r["adjusted"] <= r["starts"]
            and (r["arm"] in ev.LAG or not r["adjusted"])
            and r["budget"] == 8
            for r in rows
        ),
        "Invalid exposure",
    )
    groups = {}
    for link in (*LINKS, "all"):

        def group(a):
            block = [r for r in rows if r["arm"] == a and link in (r["link"], "all")]
            counts = {
                k: sum(r[k] for r in block)
                for k in (
                    "passed",
                    "fall",
                    "clean_pass",
                    "stop",
                    "wall",
                    "starts",
                    "adjusted",
                    "sent",
                    "received",
                )
            }
            n = counts["received"]
            delta = [
                int(r["passed"])
                - int(
                    table[
                        ("confirm" if a in ("confirm", "queue") else "orient"),
                        r["link"],
                        r["case"],
                        r["seed"],
                    ]["passed"]
                )
                for r in block
            ]
            return dict(
                **counts,
                n=len(block),
                gains=delta.count(1),
                losses=delta.count(-1),
                nominal_mae_ms=sum(r["nominal_ms"] for r in block) / n if n else None,
                locked_mae_ms=sum(r["absolute_ms"] for r in block) / n if n else None,
            )

        groups[link] = {a: group(a) for a in ARMS}
    return groups


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    check(ev.BUILD / "g1_anchor_sim", plan["native"]["g1_anchor_sim"])
    require(plan["cases"] == ev.matrix(), "Inconsistent inputs")
    cases = [c for c in plan["cases"] if c["group"] == "both"]
    timings = ev.pv.old.timings()
    stamp = dict(
        arms=list(ARMS),
        links={k: list(v) for k, v in LINKS.items()},
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        source_sha256=sha(Path(__file__)),
        cases=[c["case"] for c in cases],
    )
    marker = ev.ROOT.parent / "stress_factorial.json"
    if not marker.exists():
        write_json(marker, stamp)
    require(ev.read(marker) == stamp, "Changed stress protocol")
    with (
        TemporaryDirectory(prefix="anchor-stress-") as tmp,
        ThreadPoolExecutor(5) as pool,
    ):
        root = Path(tmp)
        (root / "g1_span_sim").symlink_to((ev.BUILD / "g1_anchor_sim").resolve())
        files = {}
        for name, h in plan["models"].items():
            files[name + ".onnx"] = (
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for c in cases:
            k = c["course"]
            files[k + ".mjb"] = (ev.ROOT / (k + ".mjb"), spec["scenes"][k]["sha256"])
        for key, (src, h) in files.items():
            shutil.copyfile(src, root / key)
            check(root / key, h)

        def collect(i):
            jobs = []

            def single(folder, arm, link, actor, c):
                r = native.execute(root, folder, actor, c, timings, spec["scenes"])
                return (
                    measure(folder, r, arm, link)
                    if not i
                    else {k: r[k] for k in ev.HASHES.values()}
                )

            for arm in ARMS:
                for link in LINKS:
                    folder = root / (str(i) + "-" + link + "-" + arm)
                    folder.mkdir()
                    for key in files:
                        (folder / key).symlink_to(root / key)
                    for seed in ev.SEEDS:
                        actor = arm + "_" + seed
                        (folder / actor).mkdir()
                        for c in cases:
                            jobs.append(
                                pool.submit(
                                    single,
                                    folder,
                                    arm,
                                    link,
                                    actor,
                                    definition(c, arm, link),
                                )
                            )
            return [job.result() for job in jobs]

        rows = collect(0)
        stats = aggregate(rows)
        print("Verifying", stats["all"], flush=True)
        repeat = collect(1)
        require(
            all(
                all(r[k] == v for k, v in t.items())
                for r, t in zip(rows, repeat, strict=True)
            ),
            "Non-reproducible transport test",
        )
    check(ev.ROOT / "matrix.json", stamp["matrix_sha256"])
    check(Path(__file__), stamp["source_sha256"])
    write_json(
        OUTPUT,
        dict(
            protocol=stamp,
            rows=rows,
            stats=stats,
            repeated=True,
            scope="Exploratory paired delay stress on the same routes. Both dynamic plant and inference replay active. Every controller receives the same 8 ms nominal budget. Queue and Anchor adapt. Gains and losses use the corresponding fixed-lag arm. Count first installation per distinct nonzero correction packet. Missing packets excluded from MAE. No promotion.",
        ),
    )


if __name__ == "__main__":
    run()
