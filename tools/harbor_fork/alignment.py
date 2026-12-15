"""Independent full-horizon checks for the one frozen fork, not an experiment launcher."""

import csv
import gzip
from itertools import groupby
from pathlib import Path
from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_fork import review as audit

OUT = audit.OUT


def table(name):
    with gzip.open(OUT / (name + ".csv.gz"), "rt", encoding="ascii") as f:
        return list(csv.DictReader(f))


def link(z):
    require(len(z) == 3500 - audit.K, "Truncated continuation")
    linked = 0
    for i, r in enumerate(z, audit.K):
        t = i * 2000
        sent = int(r["packet"]) - 1
        require(
            int(r["tick"]) == i
            and int(r["now"]) == t
            and int(r["sensor"]) == t - 8000
            and int(r["scan"]) == t - t % 20000
            and int(r["source"]) <= t
            and int(r["sent"]) == sent * 2000 <= t
            and int(r["rx_source"]) <= sent * 2000,
            "Invalid timestamp",
        )
        if sent >= audit.K:
            origin = z[sent - audit.K]
            require(
                origin["tx"] == r["rx"]
                and origin["source"] == r["rx_source"]
                and origin["seq"] == r["applied_seq"],
                "Wrong packet payload",
            )
            linked += 1
    return linked


def events(rows, k):
    result = []
    for label, group in groupby(rows, key=lambda r: r[k]):
        g = list(group)
        if k == "wall" and label == "-":
            continue
        start = int(g[0]["tick"])
        if k == "support" and start > 2220:
            break
        result.append(dict(label=label, first_post_ms=2 * (start + 1), ticks=len(g)))
    return result


def report():
    cfg = raw(OUT.parent / "wall/protocol.json")["groups"]["267"]["case"]
    require(
        not cfg["timed"]
        and not {"--durations", "--fallback", "--async"}.intersection(cfg["flags"]),
        "Unsupported worker mode",
    )
    reports = {}
    calls = []
    for m in ("noop", "shadow"):
        result = audit.inspect(m)
        require(result == raw(OUT / (m + "-review.json")), "Edited result")
        receipt = raw(OUT / (m + ".json"))
        require(
            receipt["normal_deterministic"]
            == {k: receipt["normal"][k] for k in ("trace", "score")},
            "Missing parent",
        )
        reports[m] = digest(OUT / (m + "-review.json"))
        a, b = (receipt[s]["read_events"] for s in ("normal", "child"))
        require(
            a[0] == b[0]
            and a[1]["solver_us"] == b[1]["solver_us"]
            and a[1]["tick"] == b[1]["tick"] == audit.K,
            "Different pending job",
        )
        # Inputs to the two pre-fork solves are shared, not two extra calls.
        calls.extend(e["solver_us"] for e in a + b[2:])
    x, y = table("shadow-normal"), table("shadow-child")
    require(
        table("noop-normal") == table("noop-child") == x, "Normal continuation mismatch"
    )
    require(
        x[0]["prefix_replies"] == y[0]["prefix_replies"],
        "Different number of observations",
    )
    matched = [link(z) for z in (x, y)]
    diffs = {
        k: audit.first_difference(x, y, k) for k in audit.HASHES + ["support", "wall"]
    }
    require(
        audit.K <= diffs["tx"] <= diffs["rx"] <= diffs["applied"] == diffs["post"]
        and diffs["input"] > diffs["post"],
        "Unexpected order",
    )
    require(
        [int(r["tick"]) for r in y if r["drop"] == "5"] == [audit.K]
        and y[0]["stage"] == "0"
        and x[0]["stage"] == "1",
        "Not a single bypass",
    )
    return dict(
        analysis=digest(Path(__file__)),
        reports=reports,
        frames=len(x),
        prefix_inferences=int(x[0]["prefix_replies"]),
        linked_receipts=matched,
        earlier_queued=len(x) - matched[0],
        solver_us=calls,
        over_budget=sum(c > 10000 for c in calls),
        first_change_ms={
            k: 2 * (v + int(k in ("post", "csv", "pose", "support", "wall")))
            for k, v in diffs.items()
            if v is not None
        },
        events={
            key: {kind: events(z, kind) for kind in ("support", "wall")}
            for key, z in (("normal", x), ("shadow", y))
        },
    )


if __name__ == "__main__":
    data = report()
    save_once(OUT / "alignment.json", data)
    print(data["first_change_ms"], data["linked_receipts"])
