"""Compare the two frozen Harbor forks. Local receipts only, no simulation."""

import csv
import gzip

from tools.bridge_review import digest, require
from tools.harbor_fork import alignment, neighbor, review
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table

OUT = neighbor.OUT


def packets(rows, start, end):
    """Check the observed episode including any unpaired tail, without padding it."""
    require(len(rows) == end - start > 0, "Unexpected end")
    linked = 0
    for i, r in enumerate(rows, start):
        t = 2000 * i
        sent = int(r["packet"]) - 1
        require(
            int(r["tick"]) == i
            and int(r["now"]) == t
            and int(r["sensor"]) == t - 8000
            and int(r["scan"]) == t - t % 20000
            and int(r["source"]) <= t
            and int(r["sent"]) == sent * 2000 <= t
            and int(r["rx_source"]) <= sent * 2000,
            "Bad packet time",
        )
        if sent >= start:
            tx = rows[sent - start]
            require(
                (r["rx"], r["rx_source"], r["applied_seq"])
                == (tx["tx"], tx["source"], tx["seq"]),
                "Wrong payload",
            )
            linked += 1
    return linked


def trace(folder, mode, label, record):
    path = folder / f"{mode}-{label}.csv.gz"
    require(digest(path) == record["trace"], "Edited trace")
    with gzip.open(path, "rt", encoding="ascii") as f:
        return list(csv.DictReader(f))


def count_jumps(record, cutoff):
    total = record["score"]["above950"]
    end = record["score"]["ticks"]
    require(0 < cutoff <= end, "Bad cutoff")
    # 267 mm recorded totals only. These are valid only for a complete window.
    if "jump_ticks" not in record:
        require(cutoff == end, "Missing jump times")
        return total
    hits = record["jump_ticks"]
    require(
        len(hits) == total
        and hits == sorted(set(hits))
        and all(0 <= j < end for j in hits),
        "Invalid jump times",
    )
    return sum(j < cutoff for j in hits)


def summarize(folder, gap, start):
    base = raw(folder / "noop.json")
    exp = raw(folder / "shadow.json")
    report = raw(folder / "shadow-review.json")
    gate = raw(folder / "noop-review.json")
    require(
        gate["receipt"] == digest(folder / "noop.json")
        and report["receipt"] == digest(folder / "shadow.json")
        and exp["gate"] == digest(folder / "noop-review.json")
        and gate["gate_passed"]
        and report["gate_passed"],
        "Unverified run",
    )
    a, b = (trace(folder, "shadow", label, exp[label]) for label in ("normal", "child"))
    require(
        a
        == trace(folder, "noop", "normal", base["normal"])
        == trace(folder, "noop", "child", base["child"])
        and gate["normal"] == gate["child"] == report["normal"]
        and gate["matched_clock_ticks"] == len(a),
        "No-op drift",
    )
    n = min(len(a), len(b))
    cutoff = start + n
    diff = {
        key: review.first_difference(a, b, key)
        for key in [*review.CLOCK, *review.HASHES, "support", "wall"]
    }
    require(
        n == report["matched_clock_ticks"]
        and diff == report["first_change_tick"]
        and all(diff[k] is None for k in review.CLOCK),
        "Clock or trace mismatch",
    )
    require(
        start
        <= diff["tx"]
        <= diff["rx"]
        <= diff["applied"]
        == diff["post"]
        < diff["input"]
        and [int(r["tick"]) for r in b if r["skip"] == "1"] == [start],
        "Unexpected intervention",
    )
    table = []
    for label, rows in (("normal", a), ("child", b)):
        record = exp[label]
        out = review.outcome(rows, record["score"])
        require(out == report[label], "Score drift")
        linked = packets(rows, start, out["ticks"])
        common = rows[:n]
        first = next((r for r in common if r["wall"] != "-"), None)
        table.append(
            dict(
                gap_mm=gap,
                arm="normal" if label == "normal" else "skip_once",
                split_tick=start,
                matched_ticks=n,
                common_end_ms=cutoff * 2,
                common_wall_ticks=sum(r["wall"] != "-" for r in common),
                common_jumps=count_jumps(record, cutoff),
                first_wall_ms=out["wall_first_ms"],
                first_wall_side=out["wall_side"],
                common_first_wall_support=first["support"] if first else None,
                episode_ms=out["ticks"] * 2,
                wall_ticks=out["wall_ticks"],
                jumps=out["jumps"],
                fall=out["fall"],
                route_complete=out["passed"],
                clean=out["clean"],
                stop=out["stop"],
                end_x_m=out["end_x_m"],
                linked_receipts=linked,
            )
        )
    return table


def compare():
    spec = neighbor.protocol()
    require(alignment.report() == raw(review.OUT / "alignment.json"), "267 mm drift")
    start = spec["split_tick"]
    table = summarize(review.OUT, 267, review.K) + summarize(OUT, 262, start)
    solves = []
    for mode in ("noop", "shadow"):
        run = raw(OUT / f"{mode}.json")
        a, b = (run[k]["read_events"] for k in ("normal", "child"))
        require(
            len(a) == len(b) == 2
            and a[0] == b[0]
            and a[1]["tick"] == b[1]["tick"] == start
            and a[1]["solver_us"] == b[1]["solver_us"],
            "Pending solve changed",
        )
        solves.extend(r["solver_us"] for r in a)
        require(
            run["normal"]["jump_ticks"] == run["child"]["jump_ticks"]
            and all(j < start for j in run["normal"]["jump_ticks"]),
            "Jumps changed",
        )
    exp = raw(OUT / "shadow.json")
    require(
        exp["normal"]["jump_ticks"] == raw(OUT / "noop.json")["normal"]["jump_ticks"],
        "Jump timing drift",
    )
    result = raw(OUT / "shadow-review.json")
    return table, dict(
        noop=digest(OUT / "noop-review.json"),
        shadow=digest(OUT / "shadow-review.json"),
        noop_ticks=raw(OUT / "noop-review.json")["matched_clock_ticks"],
        common_ticks=result["matched_clock_ticks"],
        first_change_ms={
            k: 2 * (v + int(k in {"post", "csv", "pose", "support", "wall"}))
            for k, v in result["first_change_tick"].items()
            if v is not None
        },
        jump_ticks=exp["normal"]["jump_ticks"],
        solver_us=solves,
        over_budget=sum(x > spec["budget_us"] for x in solves),
        scope="262 mm fixed simulation clock. Count each shared solve once per process.",
    )


if __name__ == "__main__":
    for mode in ("noop", "shadow"):
        neighbor.run(mode, collect=False)
    table, verification = compare()
    save_table(OUT / "comparison.csv", table)
    save_once(OUT / "verification.json", verification)
