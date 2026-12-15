"""Portable paired checks for one intervention. No simulator or live trajectory cache."""

from collections import Counter
from pathlib import Path
from statistics import mean, median
from math import isclose, isfinite, ceil
from tools import bridge_review as br
from tools.harbor_handoff.protocol import (
    OUT,
    ARMS,
    DELAY,
    VOTES,
    parent,
    digest,
    locked,
    raw,
    require,
    save_once,
)


def bits(blob, n):
    text = "".join(format(v, "08b") for v in bytes.fromhex(blob))
    require(n <= len(text) < n + 8 and "1" not in text[n:], "Invalid bit length")
    return [v == "1" for v in text[:n]]


def decision(prob, arm):
    """Offline run-length reconstruction. Indices start at zero."""
    require(
        arm in (*ARMS, DELAY)
        and len(prob) <= 96
        and all(0 <= f <= 1 and isfinite(f) for f in prob),
        "Arm or probability",
    )

    def crossing(n):
        return next(
            (
                i
                for i in range(n - 1, len(prob))
                if min(prob[i + 1 - n : i + 1]) >= 0.50
            ),
            None,
        )

    warn = crossing(3)
    grant = None
    if arm == "hblend":
        grant = warn
    if arm == DELAY and warn is not None and warn + 10 < len(prob):
        grant = warn + 10
    if arm == "hpersist":
        grant = crossing(VOTES)
    return warn, grant


def verify_window(w, arm):
    duration = w["length"]
    prob = w["probability"]
    require(
        w["side"] in (0, 1)
        and w["n"] == min(96, duration) == len(prob)
        and duration == len(w["scale"]) == len(w["cost_us"])
        and duration > 0,
        "Window length",
    )
    warning, start = decision(prob, arm)
    require(
        w["warning"] == ([] if warning is None else [warning])
        and w["grant"] == ([] if start is None else [start]),
        "Authorization timing",
    )
    acted = bits(w["applied"], duration)
    for i, (v, c) in enumerate(zip(w["scale"], w["cost_us"], strict=True)):
        u = 0.0 if start is None else min(1.0, max(0.0, (i + 1 - start) / 12.0))
        require(
            isfinite(c)
            and c >= 0
            and isclose(v, 1.0 - 0.2 * u * u * (3.0 - 2.0 * u), abs_tol=2e-9)
            and (not acted[i] or v < 1.0),
            "Unauthorized gain",
        )
    truth = bits(w["truth"], w["truth_count"])
    require(
        w["truth_count"] <= 100
        and w["ds_ms"] == 2 * sum(truth)
        and isfinite(w["peak_n"])
        and w["peak_n"] >= 0,
        "Force evidence",
    )

    # A command indexed j is computed before integration. Its +10 ms
    # target is the fifth post-step sample, not the sixth.
    def observed(j):
        return truth[j + 4] if j is not None and j + 4 < len(truth) else None

    return dict(
        warning=warning,
        grant=start,
        applied=sum(acted),
        warning_target=observed(warning),
        grant_target=observed(start),
        low_at_grant=start is not None and prob[start] < 0.50,
        after_low=sum(
            hit and i < len(prob) and prob[i] < 0.50 for i, hit in enumerate(acted)
        ),
        after_horizon=sum(acted[len(prob) :]),
    )


def original_replay(r, old):
    require(
        old["physical"] == [r[k] for k in parent.HASHES]
        and all(
            r[k] == old[k]
            for k in (
                "passed",
                "clean_pass",
                "fall",
                "stop",
                "ticks",
                "above950",
                "window_rmse",
            )
        ),
        "Harbor baseline changed",
    )
    for w, a in zip(r["windows"], old["plans"], strict=True):
        require(
            w["t"] == a["t"]
            and w["side"] == a["side"]
            and w["warning"] == ([] if a["latch"] is None else [a["latch"]])
            and sum(bits(w["applied"], w["length"])) == a["acted"],
            "Old decision drift",
        )
        if not a.get("censored"):
            require(
                w["ds_ms"] == a["ds_ms"] and abs(w["peak_n"] - a["peak_n"]) <= 5.01e-6,
                "Old force metrics",
            )
        if "bits" in a:
            require(
                w["truth"] == a["bits"][0]
                and bits(a["bits"][3], w["n"]) == [x >= 0.5 for x in w["probability"]],
                "Old forecast or force changed",
            )


def same_motion(r, ref):
    return all(r[k] == ref[k] for k in br.PHYSICAL)


def verify_prefix(r, ref, first):
    """Cross-check the archived subset in addition to the full runtime hashes."""

    def commands(row):
        return (
            [p for p in row["posts"] if p <= first],
            [
                (e["tick"], e["age"], e["reason"])
                for e in row["events"]
                if e["tick"] <= first
            ],
        )

    require(commands(r) == commands(ref), "Request prefix")

    def samples(row):
        for w in row["windows"]:
            if w["t"] > first:
                break
            pre = first - w["t"]
            # Includes the current forecast, excludes physical results at
            # that tick. Forces are compared only for retrospective audit.
            yield (
                w["t"],
                w["side"],
                w["probability"][: pre + 1],
                w["scale"][:pre],
                bits(w["truth"], w["truth_count"])[:pre],
                bits(w["applied"], w["length"])[:pre],
            )

    require(list(samples(r)) == list(samples(ref)), "Archived prefix mismatch")
    if first == r["ticks"]:
        require(r["prefix"] == ref["prefix"] and same_motion(r, ref), "No-grant drift")
    if same_motion(r, ref):
        require(
            all(
                r[k] == ref[k]
                for k in (
                    "passed",
                    "fall",
                    "clean_pass",
                    "stop",
                    "ticks",
                    "wall",
                    "pit",
                    "end_x_m",
                    "window_rmse",
                    "above950",
                )
            ),
            "Different scores for same motion",
        )


def first_reference(arm, ref):
    """First would-be grant on the unchanged no-action trajectory only."""
    for w in ref["windows"]:
        warning, j = decision(w["probability"], arm)
        if j is None:
            continue
        truth = bits(w["truth"], w["truth_count"])
        return dict(
            tick=w["t"] + j,
            local=j,
            warning=warning,
            p=w["probability"][j],
            last_post_step=truth[j - 1] if 0 < j <= len(truth) else None,
            target=truth[j + 4] if j + 4 < len(truth) else None,
        )
    return None


def contrasts(pairs):
    def panel(arm):
        return {k: v["records"][arm] for k, v in pairs.items()}

    base, new = panel("hwatch"), panel("hpersist")
    result = {}
    for arm in ("hblend", DELAY):
        if arm not in next(iter(pairs.values()))["records"]:
            continue
        other = panel(arm)
        delta = br.compare(other, new)
        delta["no_action_vs_watch"] = [
            k for k, r in new.items() if same_motion(r, base[k])
        ]
        delta["same_motion_as_comparator"] = [
            k for k, r in new.items() if same_motion(r, other[k])
        ]
        delta["restored_by_abstention"] = [
            k
            for k, r in new.items()
            if same_motion(r, base[k])
            and (
                k in delta["avoided_fall"]
                or k in delta["gained"]
                or k in delta["clean_gained"]
            )
        ]
        result[arm] = delta
    return result


def timing_report(rows):
    tagged = [(r["actor"].rsplit("_", 1)[0], r) for r in rows]
    stats = {}
    for arm in ("all", *ARMS, DELAY):
        part = [r for a, r in tagged if arm == "all" or a == arm]
        timed = [(br.key(r), r["actor"], e) for r in part for e in r["events"]]
        missed = [
            dict(key=k, actor=a, **e) for k, a, e in timed if e["solver_us"] > 10000
        ]
        stats[arm] = dict(
            runs=len(part),
            no_post=sum(not r["posts"] for r in part),
            unresolved=sum(len(r["posts"]) - len(r["events"]) for r in part),
            solver=timing([e["solver_us"] for _, _, e in timed], 10000),
            adopted=timing(
                [e["solver_us"] for _, _, e in timed if e["reason"] == 0], 10000
            ),
            predictor=timing(
                [t for r in part for w in r["windows"] for t in w["cost_us"]], 2000
            ),
            missed=missed,
        )
    return stats


def verify_row(r, arm, ref):
    require(
        r["actor"] == arm + "_" + ref["actor"].split("_")[-1]
        and 0 < r["ticks"] <= 3500
        and all(len(r[f]) == 64 for f in (*br.PHYSICAL, "diag_sha256")),
        "Trial identity",
    )
    events = r["events"]
    posts = r["posts"]
    require(
        all(0 <= t < r["ticks"] for t in posts)
        and all(
            0 <= e["tick"] < r["ticks"]
            and (i + 1 == len(posts) or e["tick"] < posts[i + 1])
            for i, e in enumerate(events)
        ),
        "Post sequence",
    )
    require(
        all(
            w["t"] >= 7
            and (
                i + 1 == len(r["windows"])
                or w["t"] + w["length"] <= r["windows"][i + 1]["t"]
            )
            for i, w in enumerate(r["windows"])
        ),
        "Overlapping windows",
    )
    require(
        len(events) <= len(r["posts"]) <= len(events) + 1
        and (len(events) == len(r["posts"]) or 0 < r["ticks"] - r["posts"][-1] <= 3),
        "Planning balance",
    )
    for e, t in zip(events, r["posts"]):
        require(
            e["age"] == 2 * (e["tick"] - t)
            and (e["age"] == 6 or (e["reason"] == 1 and 0 <= e["age"] < 6))
            and e["reason"] in range(5)
            and isfinite(e["solver_us"])
            and e["solver_us"] >= 0,
            "Read clock or decision",
        )
    require(
        [w["t"] for w in r["windows"]]
        == [e["tick"] for e in events if e["reason"] == 0],
        "Adoption mismatch",
    )
    audits = []
    for w in r["windows"]:
        require(
            w["t"] + w["length"] <= r["ticks"]
            and w["truth_count"] == min(100, r["ticks"] - w["t"]),
            "Truncation",
        )
        audits.append(verify_window(w, arm))
    first = next(
        (w["t"] + w["grant"][0] for w in r["windows"] if w["grant"]), r["ticks"]
    )
    p = r["prefix"]
    require(
        first == p["tick"] and len(p["actual"]) == 64 and p["actual"] == p["watch"],
        "Pre-action divergence",
    )
    # Replay the first permission on the no-action reference, before
    # the candidate can have changed any subsequent sensor observation.
    verify_prefix(r, ref, first)
    independent = []
    for w in ref["windows"]:
        _, grant = decision(w["probability"], arm)
        if grant is not None:
            independent.append(grant + w["t"])
    require(
        first == (independent[0] if independent else ref["ticks"]),
        "First action mismatch",
    )
    if not any(item["applied"] for item in audits):
        require(
            all(r[f] == ref[f] for f in br.PHYSICAL),
            "Inert intervention changed physics",
        )
    return audits


def load(batches=None):
    plan = locked()
    build = raw(OUT / "build.json")
    br.verify_sources(build["sources"])
    parent_doc = parent.verify()
    old = parent.group(parent_doc["rows"])
    scenes = parent_doc["protocol"]["scenes"]
    pairs = {}
    receipts = {}
    for batch in dict.fromkeys(p["batch"] for p in plan["pairs"]):
        if batches is not None and batch not in batches:
            continue
        path = OUT / (batch + ".json")
        doc = raw(path)
        receipts[batch] = digest(path)
        state = doc["resources"]
        require(
            doc["batch"] == batch
            and doc["build"] == digest(OUT / "build.json")
            and not state["other_simulators"]
            and state["idle_fraction"] > 0.50
            and state["shm_bytes"] > 2 * 1024**3
            and state["available_kib"] > 3 * 1024**2,
            "Build or resource check",
        )
        spec = [p for p in plan["pairs"] if p["batch"] == batch]
        require(
            set(doc["scenes"])
            == {plan["cases"][p["key"].split("/")[0]]["course"] for p in spec}
            and all(
                k not in scenes or scenes[k] == v for k, v in doc["scenes"].items()
            ),
            "Course mismatch",
        )
        groups = br.group(doc["rows"])
        require(set(groups["hwatch"]) == {p["key"] for p in spec}, "Missing paired run")
        for item in spec:
            k = item["key"]
            require(list(groups) == item["arms"] and k not in pairs, "Arm coverage")
            ref = groups["hwatch"][k]
            pairs[k] = dict(cohort=item["cohort"], records={}, audit={})
            for arm, table in groups.items():
                r = table[k]
                if item["cohort"] in ("failure", "boundary") and arm in (
                    "hwatch",
                    "hblend",
                ):
                    original_replay(r, old[arm][k])
                pairs[k]["records"][arm] = r
                pairs[k]["audit"][arm] = verify_row(r, arm, ref)
    require(
        bool(pairs) and (batches is None or set(batches) == set(receipts)),
        "Missing batch",
    )
    return pairs, receipts


def timing(v, budget):
    if not v:
        return dict(n=0, over=0)
    return dict(
        n=len(v),
        over=sum(x > budget for x in v),
        median_us=median(v),
        p99_us=sorted(v)[ceil(0.99 * len(v)) - 1],
        maximum_us=max(v),
    )


def score(pairs):
    arms = next(iter(pairs.values()))["records"]
    base = {k: p["records"]["hwatch"] for k, p in pairs.items()}
    scores = {}
    for arm in arms:
        rows = {k: p["records"][arm] for k, p in pairs.items()}
        delta = br.compare(base, rows)
        valid = [
            k
            for k in rows
            if all(
                r["windows"] and r["windows"][0]["truth_count"] == 100
                for r in (base[k], rows[k])
            )
        ]
        peak = (
            mean(
                rows[k]["windows"][0]["peak_n"] - base[k]["windows"][0]["peak_n"]
                for k in valid
            )
            if valid
            else None
        )
        audit = [a for p in pairs.values() for a in p["audit"][arm]]
        actions = [a for a in audit if a["applied"]]
        solves = [e["solver_us"] for r in rows.values() for e in r["events"]]
        costs = [v for r in rows.values() for w in r["windows"] for v in w["cost_us"]]
        scores[arm] = dict(
            **{
                f: sum(r[f] for r in rows.values())
                for f in ("passed", "clean_pass", "fall", "wall", "stop", "above950")
            },
            vs_watch=delta,
            triggered_windows=len(actions),
            acted_ticks=sum(a["applied"] for a in actions),
            grant_target_counts=dict(Counter(str(a["grant_target"]) for a in actions)),
            applied_after_horizon=sum(a["after_horizon"] for a in actions),
            applied_low_forecast=sum(a["after_low"] for a in actions),
            peak_delta_n=peak,
            peak_pairs=len(valid),
            solve=timing(solves, 10000),
            predictor=timing(costs, 2000),
            screen=bool(
                delta["changed"]
                and actions
                and delta["screen"]
                and peak is not None
                and peak <= 0
            ),
        )
    return scores


def report():
    pairs, receipts = load()
    groups = {
        name: {k: p for k, p in pairs.items() if p["cohort"] == name}
        for name in ("failure", "boundary", "reseed", "new")
    }
    results = {k: score(group) for k, group in groups.items()}
    comparisons = {k: contrasts(group) for k, group in groups.items()}
    times = timing_report([r for p in pairs.values() for r in p["records"].values()])
    status = {
        k: {
            arm: dict(
                first=r["prefix"]["tick"] if r["prefix"]["tick"] < r["ticks"] else None,
                watch_reference=first_reference(arm, p["records"]["hwatch"]),
                same_as_watch=same_motion(r, p["records"]["hwatch"]),
                passed=r["passed"],
                clean=r["clean_pass"],
                fall=r["fall"],
                stop=r["stop"],
                acted_ticks=sum(a["applied"] for a in p["audit"][arm]),
                solver_over=sum(e["solver_us"] > 10000 for e in r["events"]),
            )
            for arm, r in p["records"].items()
        }
        for k, p in pairs.items()
    }
    return dict(
        protocol=digest(OUT / "protocol.json"),
        build=digest(OUT / "build.json"),
        receipts=receipts,
        pairs=len(pairs),
        runs=sum(len(p["records"]) for p in pairs.values()),
        analysis_sha256=digest(Path(__file__)),
        cohorts=results,
        contrasts=comparisons,
        decisions=status,
        timing=times,
        default_changed=False,
        hardware_validated=False,
    )


if __name__ == "__main__":
    doc = report()
    save_once(OUT / "summary.json", doc)
    for k, v in doc["cohorts"].items():
        print(
            k,
            [
                (arm, s["passed"], s["clean_pass"], s["fall"], s["screen"])
                for arm, s in v.items()
            ],
        )
