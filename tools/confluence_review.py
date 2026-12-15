"""Recompute scores for Confluence using portable files and the standard library."""

from collections import Counter
import csv
import io
import json
import math
import argparse
from hashlib import sha256
from tools import bridge_review as br
from tools.bridge_review import (
    require,
    digest,
    key,
    group,
    compare,
    verify_sources,
    PHYSICAL,
)

OUT = br.ROOT / "review/g1-confluence"
SIZES = {"counter": 392, "routes": 336, "rest": 291, "sweep": 70}
SCENARIOS = "clearance rms capture wrench work peak delta".split()


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def cost(d, prefix):
    _, height, y, wrench, effort, peak, loss = (d[prefix + k] for k in SCENARIOS)
    return (
        height**2
        + 0.55 * y**2
        + 4 * wrench**2
        + 0.08 * effort
        + 6 * max(0.0, peak - 0.95) ** 2
        + 0.40 * loss**2
    )


def decision(d, ack, nominal):
    if not d["referencevalid"] or not d["alternatevalid"]:
        return (0.0, 0.0, 0.0, 0.0, False)
    s = min(0.75, max(0.1, ack[2] / 32.0 + ack[3] / 8.0))
    risk = worst_loss = extra = 0.0
    worst = -1e20
    for j, w in enumerate(((1.0 - s) / 2, (1.0 - s) / 2, s)):
        if nominal and j != 1:
            continue
        a, b = "reference" + str(j), "alternate" + str(j)
        delta = cost(d, b) - cost(d, a)
        risk += delta * (1.0 if nominal else w)
        worst = max(worst, delta)
        worst_loss = max(worst_loss, d[a + "clearance"] - d[b + "clearance"])
        extra = max(extra, d[b + "wrench"] - max(1.0, d[a + "wrench"]))
    accept = risk < -0.01 and worst <= 0.05 and worst_loss <= 0.05 and extra <= 0.0
    return risk, worst, worst_loss, extra, accept


def guard_choice(d, margin=1.5):
    return bool(
        d
        and d["cfActive"]
        and d["referencevalid"]
        and d["alternatevalid"]
        and d["referencesupport"] < 0.35
        and d["referenceduty"] < 0.50
        and d["cfMean"] < -margin
        and d["cfLoss"] <= 0.10
        and d["cfWrench"] <= 0
    )


def verify_decision(row, arm):
    requests = row["requests"]
    require(
        len(requests) == row["posted"] == len(row["events"])
        and 0 < row["ticks"] <= 3500,
        "Invalid post count",
    )
    require(row["plans"] == sum(q["drop"] == 0 for q in requests), "Plan count")
    for j, (q, event) in enumerate(zip(requests, row["events"])):
        require(
            q["tick"] + 3 == event["tick"]
            and event["age"] == 6
            and q["drop"] == event["reason"],
            "Adoption clock",
        )
        lo, hi, h, recent, last = q["ack"]
        require(
            0 <= lo <= hi <= 24
            and 0 <= recent <= min(h, 4)
            and h <= 16
            and 0 <= last <= 24,
            "Invalid echo",
        )
        if j:
            require(q["lead"] == 6, "Second intervention")
            continue
        d = row["preview"]
        active = hi <= 20 and hi - lo >= 4 and h >= 2 and q["bus"] <= 14
        require(
            d["cfActive"] == active and all(math.isfinite(v) for v in d.values()),
            "Unexpected evaluation",
        )
        a, b, c, e, yes = decision(d, q["ack"], arm == "cfnom")
        require(
            # Independent reconstruction from ten significant figures.
            all(
                math.isclose(v, d[k], rel_tol=3e-7, abs_tol=2e-5)
                for k, v in zip(
                    ("cfMean", "cfWorst", "cfLoss", "cfWrench"), (a, b, c, e)
                )
            )
            and d["cfAccept"] == yes,
            "Joint decision",
        )
        lead = 6
        if active:
            if arm == "cfguard":
                lead = 0 if guard_choice(d) else 6
            elif arm.startswith(("cfL", "cfR")):
                lead = int(arm[-1])
            elif arm == "cfzero":
                lead = 0
            elif arm == "cfhalf" or (yes and arm in ("cfnom", "cfjoint", "cfboth")):
                lead = 3
        require(lead == q["lead"] == d["cfLead"], "Invalid intervention")


def baseline():
    return {
        key(r): r
        for tag in (*br.PANELS, "jitter")
        for r in br.read(tag)["rows"]
        if r["actor"].startswith("pulse_")
    }


def same(r, t):
    return all(
        r[k] == t[k]
        for k in (*PHYSICAL, "fall", "passed", "clean_pass", "stop", "above950")
    )


def summarize(arms):
    base = arms["cfbase"]
    totals = {}
    verdict = {}
    for arm, rows in arms.items():
        totals[arm] = dict(
            n=len(rows),
            **{
                m: sum(r[m] for r in rows.values())
                for m in (
                    "passed",
                    "clean_pass",
                    "fall",
                    "stop",
                    "wall",
                    "above950",
                    "plans",
                )
            },
            leads=dict(
                Counter(
                    str(r["requests"][0]["lead"]) if r["requests"] else "none"
                    for r in rows.values()
                )
            ),
        )
        if arm != "cfbase":
            verdict[arm] = compare(base, rows)
    if "cfboth" in arms:
        verdict["cfboth_vs_joint"] = compare(arms["cfjoint"], arms["cfboth"])
    return dict(totals=totals, vs=verdict)


def validate(tag, doc, prior):
    p = doc["protocol"]
    raw = (json.dumps(p, indent=2, allow_nan=False) + "\n").encode()
    require(
        sha256(raw).hexdigest() == doc["protocol_sha256"] and tag == p["suite"],
        "Protocol changed",
    )
    verify_sources(p["sources"])
    records = doc["rows"]
    arms = group(records)
    expected = {case + "/" + seed for case, seed in p["pairs"]}
    require(
        len(records) == SIZES[tag] == len(p["pairs"]) * len(p["arms"])
        and set(arms) == set(p["arms"])
        and all(r.keys() == expected for r in arms.values()),
        "Cohort coverage",
    )
    for arm, table in arms.items():
        for k, row in table.items():
            verify_decision(row, arm)
            require(row["group"] == p["cases"][row["case"]]["group"], "Group changed")
            if tag in ("counter", "sweep") and arm in ("cfbase", "cfL6"):
                require(same(row, prior[k]), "Pulse divergence")
    if tag == "rest":
        arms["cfbase"] = {k: prior[k] for k in expected}
    if tag != "sweep":
        for k, base in arms["cfbase"].items():
            if tag != "rest" and base["requests"]:
                sig = base["preview"]["cfSignature"]
                require(
                    all(
                        table[k]["preview"]["cfSignature"] == sig
                        for table in arms.values()
                    ),
                    "Different first state",
                )
            for a in ("cfjoint", "cfnom", "cfzero", "cfhalf"):
                if a not in arms:
                    continue
                row = arms[a][k]
                lead = row["requests"][0]["lead"] if row["requests"] else 6
                if lead == 6:
                    require(same(row, base), "Inactive drift")
                if lead == 3 and "cfhalf" in arms:
                    require(same(row, arms["cfhalf"][k]), "Half advance drift")
            both = arms["cfboth"][k]
            if not both["requests"] or both["requests"][0]["lead"] == 6:
                require(same(both, arms["cfdrive"][k]), "Receiver drift")
            if base["group"] == "fixed":
                require(
                    all(same(t[k], base) for t in arms.values()), "Constant link drift"
                )
    return arms


def guard_fit(panel):
    base = panel["cfbase"]
    take = panel["cfzero"]

    def select(keys):
        for threshold in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
            chosen = [
                k for k in keys if guard_choice(take[k].get("preview"), threshold)
            ]
            if chosen and all(
                not any(take[k][m] and not base[k][m] for m in ("fall", "stop"))
                and not any(
                    base[k][m] and not take[k][m] for m in ("passed", "clean_pass")
                )
                for k in chosen
            ):
                return threshold
        return None

    require(select(base) == 1.5, "Calibration mismatch")
    # Refit leaving all policy and transport seeds for each geometry out.
    held = {}
    margins = {}
    for name in sorted({k.split("_v")[0] for k in base}):
        keys = [k for k in base if k.split("_v")[0] == name]
        t = select([k for k in base if k not in keys])
        margins[name] = t
        for k in keys:
            held[k] = (
                take[k]
                if t is not None and guard_choice(take[k].get("preview"), t)
                else base[k]
            )
    return dict(margins=margins, held_out=compare(base, held))


def guard_panels(guard, arms):
    p = guard["protocol"]
    require(
        sha256((json.dumps(p, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        == guard["protocol_sha256"],
        "Changed guard design",
    )
    verify_sources(p["sources"])
    data = group(guard["rows"])
    rows = data["cfguard"]
    require(
        len(data) == 1
        and len(rows) == len(p["pairs"]) == 201
        and set(rows) == {k + "/" + s for k, s in p["pairs"]},
        "Guard coverage",
    )
    result = {}
    for tag in ("counter", "routes", "rest"):
        suite = arms[tag]
        base = suite["cfbase"]
        chosen = {}
        for k, old in base.items():
            trial = rows[k]
            verify_decision(trial, "cfguard")
            chosen[k] = trial
            if "cfzero" in suite:
                zero = suite["cfzero"][k]
                require(
                    same(trial, zero if guard_choice(zero.get("preview")) else old),
                    "Guard physical drift",
                )
            if trial["requests"] and trial["requests"][0]["lead"] == 0:
                require(trial["preview"]["cfMean"] < -1.5, "Insufficient gain")
            else:
                require(same(trial, old), "Inactive guard drift")
        result[tag] = summarize(dict(cfbase=base, cfguard=chosen))
    return result


def timing(wall, parallel=False):
    runner = "confluence_race.py" if parallel else "confluence_wall.py"
    require(
        wall["parent"] == digest(OUT / "routes.json")
        and wall["source"] == digest(br.ROOT / "tools" / runner),
        "Different timing source",
    )
    parent = read("routes")
    matrix = group(parent["rows"])["cfjoint"]
    cases = {k: r["pose_sha256"] for k, r in matrix.items() if r["group"] == "stress"}
    if parallel:
        verify_sources(wall["files"])
        require(
            len(wall["parity"]) == 12
            and {r["key"]: r["pose"] for r in wall["parity"]} == cases,
            "Parallel parity",
        )
        for r in wall["rows"]:
            for j, q in enumerate(r["requests"]):
                if "admit" not in q:
                    continue
                require(
                    not q["raced"] or (j == 0 and r["actor"].startswith("cfworker_")),
                    "Stale pairing",
                )
                require(
                    q["ready"] == q["paired"]
                    and (q["raced"] or not q["ready"])
                    and (q["ready"] or q["lead"] == 6),
                    "Unpublished candidate",
                )
    else:
        require(wall["native"] == parent["protocol"]["native"], "Timing build")
    live = group(wall["rows"])
    require(
        set(live) == {"worker", "cfworker"} and len(wall["rows"]) == 12,
        "Timing coverage",
    )
    result = {}
    for arm, episodes in live.items():
        requests = [p for row in episodes.values() for p in row["requests"]]
        d = wall["timing_us"][arm]["deadline"]
        require(
            sum(row["ticks"] for row in episodes.values()) == d["n"]
            and sum(row["timing_us"]["deadline"]["over"] for row in episodes.values())
            == d["over"],
            "Timing count",
        )
        require(
            all(
                not q.get("admit") or max(q["age_ms"], q["wall_ms"]) <= 10
                for q in requests
            ),
            "Late adoption",
        )
        result[arm] = dict(
            deadline=d,
            requests=len(requests),
            raced=sum(q.get("raced", q.get("paired", False)) for q in requests),
            first_admitted=sum(
                bool(r["requests"] and r["requests"][0].get("admit"))
                for r in episodes.values()
            ),
            paired=sum(q.get("paired", 0) for q in requests),
            adopted=sum(q.get("admit", 0) for q in requests),
            unread=sum(r["unread"] for r in episodes.values()),
        )
    return result


def generate():
    raw = {tag: read(tag) for tag in SIZES}
    prior = baseline()
    arms = {tag: validate(tag, d, prior) for tag, d in raw.items()}
    require(
        len({raw[tag]["protocol"]["native"] for tag in ("rest", "routes", "counter")})
        == 1,
        "Controller mismatch",
    )
    require(
        not arms["counter"]["cfbase"].keys() & arms["rest"]["cfbase"].keys(),
        "Overlapping tests",
    )
    history = {
        c["course"]
        for tag in (*br.PANELS, "jitter")
        for c in br.read(tag)["protocol"]["cases"]
    }
    fresh = {c["course"] for c in raw["routes"]["protocol"]["cases"].values()}
    require(len(fresh) == 6 and not fresh & history, "Geometry leak")
    for arm, table in arms["sweep"].items():
        for k, r in table.items():
            alias = {
                "cfL0": "cfzero",
                "cfL3": "cfhalf",
                "cfL6": "cfbase",
                "cfR6": "cfdrive",
            }.get(arm)
            if alias:
                require(same(r, arms["counter"][alias][k]), "Cross-build drift")
    panels = {tag: summarize(v) for tag, v in arms.items() if tag != "sweep"}
    panels["sweep"] = summarize(dict(arms["sweep"], cfbase=arms["sweep"]["cfL6"]))
    grouped = {}
    freshrows = arms["routes"]
    for link in ("early", "jitter", "fixed", "stress"):
        grouped[link] = summarize(
            {
                a: {k: r for k, r in t.items() if r["group"] == link}
                for a, t in freshrows.items()
            }
        )
    guard = read("guard")
    guards = guard_panels(guard, arms)
    raw["guard"] = guard
    export = io.StringIO()
    w = csv.writer(export, lineterminator="\n")
    w.writerow(
        [
            "suite",
            *br.COLUMNS,
            "first_lead_ms",
            "cfMean",
            "cfLoss",
            "cfWrench",
            "cfSignature",
        ]
    )
    for tag, d in raw.items():
        for row in d["rows"]:
            w.writerow(
                [
                    tag,
                    *[row[k] for k in br.COLUMNS],
                    row["requests"][0]["lead"] if row["requests"] else None,
                    *[
                        row.get("preview", {}).get(k)
                        for k in ("cfMean", "cfLoss", "cfWrench", "cfSignature")
                    ],
                ]
            )
    summary = dict(
        logical_trials=sum(SIZES.values()) + len(guard["rows"]),
        guard=guards,
        calibration=guard_fit(arms["counter"]),
        wall=timing(read("wall")),
        race=timing(read("race"), True),
        default_enabled=False,
        panels=panels,
        links=grouped,
        evidence={
            tag: digest(OUT / (tag + ".json"))
            for tag in [
                *SIZES,
                "guard",
                "wall",
                "race",
                "joint-model",
                "joint-predictions",
                "contact-model",
                "contact",
                "contact-stream",
                "contact-native",
                "contact-windows",
                "drive",
                "drive-shadow",
                "hold",
            ]
        },
    )
    return {
        "scores.csv": export.getvalue().encode(),
        "summary.json": (
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, data in generate().items():
        p = OUT / name
        if args.verify:
            require(p.read_bytes() == data, "Stale " + name)
        else:
            p.write_bytes(data)
        print(name, digest(p))


if __name__ == "__main__":
    main()
