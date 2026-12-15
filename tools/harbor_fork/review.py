"""Offline checks of sequential, process-local Harbor branches."""

import argparse
import csv
import gzip
from pathlib import Path

from tools.bridge_review import ROOT, PHYSICAL, digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_wall.plan import SCORES

HERE = Path(__file__).resolve().parent
OUT = ROOT / "review/g1-harbor-handoff/fork"
LOCK = "25b937f6c1e2d854d1afb039d902f4ab05969d0e9cad45d0343e44f0598fc07a"
K = 2044
HASHES = "pre input policy tx rx applied post csv pose diagnostic".split()
CLOCK = "tick now sensor scan source packet sent rx_source seq applied_seq".split()
SCORE = [*SCORES, *PHYSICAL]


def protocol():
    f = OUT / "protocol.json"
    require(digest(f) == LOCK, "Protocol drift")
    spec = raw(f)
    for name, h in spec["source"].items():
        require(digest(OUT.parent / name) == h, "Source drift")
    return spec


def check_trace(rows, score, shadow):
    require(
        len(rows) == score["ticks"] - K > 0 and score["ticks"] <= 3500, "Trace length"
    )
    prev = None
    for i, r in enumerate(rows, K):
        require(
            int(r["tick"]) == i
            and int(r["split_tasks"]) == 1
            and int(r["prefix_replies"]) == int(rows[0]["prefix_replies"]) > 0
            and int(r["now"]) == i * 2000
            and int(r["nstate"]) > 0
            and int(r["shadow"]) == shadow
            and int(r["skip"]) == (shadow and i == K),
            "Fork clock",
        )
        require(
            all(
                len(r[k]) == 64 and all(c in "0123456789abcdef" for c in r[k])
                for k in HASHES
            ),
            "Missing SHA256",
        )
        require(
            int(r["sensor"]) <= int(r["now"])
            and int(r["scan"]) <= int(r["now"])
            and int(r["sent"]) <= int(r["now"])
            and int(r["rx_source"]) <= int(r["sent"]),
            "Future packet",
        )
        require((int(r["drop"]) == 5) == (shadow and i == K), "Unexpected suppression")
        if prev:
            require(
                prev["post"] == r["pre"] and prev["nstate"] == r["nstate"],
                "Broken integration chain",
            )
        prev = r
    require(
        rows[0]["read"] == "1"
        and rows[0]["age"] == "6"
        and int(rows[0]["admit"]) == int(not shadow)
        and int(rows[0]["drop"]) == (5 if shadow else 0),
        "Pending job not consumed",
    )


def first_difference(a, b, key):
    return next((int(x["tick"]) for x, y in zip(a, b) if x[key] != y[key]), None)


def outcome(rows, score):
    return dict(
        ticks=score["ticks"],
        passed=score["passed"],
        clean=score["clean_pass"],
        fall=score["fall"],
        stop=score["stop"],
        pit=score["pit"],
        wall=score["wall"],
        end_x_m=score["end_x_m"],
        jumps=score["above950"],
        rmse=score["window_rmse"],
        wall_first_ms=next(
            (2 * (int(r["tick"]) + 1) for r in rows if r["wall"] != "-"), None
        ),
        wall_side=next((r["wall"] for r in rows if r["wall"] != "-"), None),
        wall_ticks=sum(r["wall"] != "-" for r in rows),
        posts=[int(r["tick"]) for r in rows if r["request"] == "1"],
        reads=[
            [int(r["tick"]), int(r["drop"]), int(r["age"])]
            for r in rows
            if r["read"] == "1"
        ],
        admits=[int(r["tick"]) for r in rows if r["admit"] == "1"],
    )


def inspect(mode):
    spec = protocol()
    path = OUT / (mode + ".json")
    receipt = raw(path)
    original = raw(OUT.parent / "wall/267.json")["rows"]["hexpire"]
    require(receipt["mode"] == mode and receipt["protocol"] == LOCK, "Identity")
    verify_sources(receipt["sources"])
    pre = receipt["resources"]
    require(
        not pre["other_simulators"]
        and pre["idle_fraction"] > 0.5
        and pre["shm_bytes"] > 2 * 1024**3
        and pre["available_kib"] > 3 * 1024**2,
        "Preflight",
    )
    parent, child = receipt["normal"], receipt["child"]
    require(
        all(parent["score"][k] == original[k] for k in SCORE), "Historical replay drift"
    )
    require(
        parent["prefix"] == child["prefix"]
        and parent["pending"] == child["pending"] == [2041, 2044, 6],
        "Pre-branch mismatch",
    )
    branches = []
    for label, d in (("normal", parent), ("child", child)):
        trace = OUT / f"{mode}-{label}.csv.gz"
        require(digest(trace) == d["trace"], "Trace changed")
        with gzip.open(trace, "rt", encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        check_trace(rows, d["score"], mode == "shadow" and label == "child")
        branches.append(rows)
    a, b = branches
    diff = {k: first_difference(a, b, k) for k in [*CLOCK, *HASHES, "support", "wall"]}
    require(all(diff[k] is None for k in CLOCK), "Exogenous or packet clock changed")
    require(
        a[0]["pre"] == b[0]["pre"] and a[0]["input"] == b[0]["input"],
        "Fork state or input mismatch",
    )
    out1, out2 = outcome(a, parent["score"]), outcome(b, child["score"])
    require(out1["wall_first_ms"] == 4414 and out1["admits"] == [K], "Parent changed")
    if mode == "noop":
        require(
            len(a) == len(b)
            and a == b
            and parent["score"] == child["score"]
            and not any(diff.values()),
            "No-op diverged",
        )
    else:
        baseline = verified_noop()
        require(
            receipt["gate"] == digest(OUT / "noop-review.json")
            and all(
                receipt[k] == baseline[k]
                for k in ("native", "sources", "assets", "normal_deterministic")
            ),
            "Build, inputs or repeat drift",
        )
        require(
            diff["tx"] is not None and diff["post"] is not None,
            "No physical intervention",
        )
    require(
        sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
        < spec["max_bytes"],
        "Archive size",
    )
    return dict(
        mode=mode,
        receipt=digest(path),
        analysis=digest(Path(__file__)),
        gate_passed=True,
        matched_clock_ticks=min(len(a), len(b)),
        state_values=int(a[0]["nstate"]),
        first_change_tick=diff,
        normal=out1,
        child=out2,
        scope="single fixed-clock process image only",
    )


def verified_noop():
    require(inspect("noop") == raw(OUT / "noop-review.json"), "No verified no-op")
    return raw(OUT / "noop.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("noop", "shadow"))
    mode = cli.parse_args().mode
    result = inspect(mode)
    save_once(OUT / (mode + "-review.json"), result)
    print(result)
