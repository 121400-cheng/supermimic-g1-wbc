"""Paired audit of the separately frozen authorization lifetime experiment."""

import math
from pathlib import Path
from tools.harbor_handoff import review as rr, protocol as pr
from tools.harbor_expiry import plan
from tools.bridge_review import digest, require, group, verify_sources, compare, key

OUT = plan.OUT


def phases(p, n):
    """Reconstruct a single triangular/trapezoidal phase envelope offline."""
    _, entry = rr.decision(p, "hpersist")
    if entry is None:
        return [0] * n, None
    end = next((j for j in range(entry, len(p)) if p[j] < 0.5), len(p))
    peak = min(12, end - entry)
    values = [
        max(0, min(12, i - entry + 1) if i < end else peak - (i - end + 1))
        for i in range(n)
    ]
    return values, end if end < n else None


def verify_expiry(r, watch, latched):
    require(key(r) == key(watch) == key(latched) and 0 < r["ticks"] <= 3500, "Case")
    require(
        r["posts"] == sorted(set(r["posts"]))
        and all(0 <= t < r["ticks"] for t in r["posts"])
        and (
            len(r["events"]) == len(r["posts"])
            or (
                len(r["posts"]) == len(r["events"]) + 1
                and r["ticks"] - r["posts"][-1] <= 3
            )
        ),
        "Pending request",
    )
    for i, (e, t) in enumerate(zip(r["events"], r["posts"])):
        require(
            e["reason"] in range(5)
            and e["age"] == 2 * (e["tick"] - t)
            and (e["age"] == 6 or e["reason"] == 1 and 0 <= e["age"] < 6)
            and e["tick"] < r["ticks"]
            and (i + 1 == len(r["posts"]) or e["tick"] < r["posts"][i + 1])
            and math.isfinite(e["solver_us"])
            and e["solver_us"] >= 0,
            "Request deadline",
        )
    require(
        [w["t"] for w in r["windows"]]
        == [e["tick"] for e in r["events"] if not e["reason"]],
        "Admissions",
    )
    audit = []
    last = 7
    for w in r["windows"]:
        p, n = w["probability"], w["length"]
        require(
            last <= w["t"]
            and w["t"] + n <= r["ticks"]
            and w["side"] in (0, 1)
            and len(p) == min(n, 96) == w["n"]
            and n == len(w["scale"]) == len(w["cost_us"])
            and n > 0
            and all(t >= 0 and math.isfinite(t) for t in w["cost_us"]),
            "Horizon",
        )
        last = w["t"] + n
        warning, entry = rr.decision(p, "hpersist")
        require(
            w["warning"] == ([] if warning is None else [warning])
            and w["grant"] == ([] if entry is None else [entry]),
            "Different entry",
        )
        truth = rr.bits(w["truth"], w["truth_count"])
        require(
            len(truth) == min(100, r["ticks"] - w["t"])
            and sum(truth) * 2 == w["ds_ms"]
            and w["peak_n"] >= 0
            and math.isfinite(w["peak_n"]),
            "Offline labels",
        )
        level, end = phases(p, n)
        acted = rr.bits(w["applied"], n)
        for value, phase, apply in zip(w["scale"], level, acted, strict=True):
            u = phase / 12
            require(
                math.isclose(value, 1.0 - 0.2 * (3 * u * u - 2 * u**3), abs_tol=2e-9)
                and (not apply or phase > 0),
                "Lifetime envelope",
            )
        audit.append(
            dict(
                grant=entry,
                warning=warning,
                applied=sum(acted),
                grant_target=truth[entry + 4]
                if entry is not None and entry + 4 < len(truth)
                else None,
                release=w["t"] + end if end is not None else None,
                after_low=sum(
                    v and i < len(p) and p[i] < 0.50 for i, v in enumerate(acted)
                ),
                after_horizon=sum(acted[96:]),
            )
        )
    entry_tick = next(
        (w["t"] + w["grant"][0] for w in r["windows"] if w["grant"]), r["ticks"]
    )
    release_tick = next(
        (a["release"] for a in audit if a["release"] is not None), r["ticks"]
    )
    for pos, ref, record, a, b in (
        (entry_tick, watch, r["prefix"], "watch", "actual"),
        (release_tick, latched, r["until_release"], "latched", "candidate"),
    ):
        require(
            record["tick"] == pos and record[a] == record[b] and len(record[a]) == 64,
            "Prefix proof",
        )
        rr.verify_prefix(r, ref, pos)
    require(r["prefix"] == latched["prefix"], "Initial action divergence")
    if not any(a["applied"] for a in audit):
        require(rr.same_motion(r, watch), "Inert switch")
    return audit


def load():
    spec = plan.locked()
    build = pr.raw(OUT / "build.json")
    verify_sources(build["sources"])
    verify_sources(pr.raw(pr.OUT / "build.json")["sources"])
    old = plan.originals()
    evidence = {}
    for f in pr.OUT.glob("*.json"):
        if f.name.startswith(("probe-", "hold", "failure", "boundary")):
            evidence.update(pr.raw(f).get("scenes", {}))
    pairs = {}
    receipts = {}
    fresh = []
    for batch in dict.fromkeys(item["batch"] for item in spec["pairs"]):
        path = OUT / (batch + ".json")
        receipts[batch] = digest(path)
        doc = pr.raw(path)
        state = doc["resources"]
        require(
            doc["build"] == digest(OUT / "build.json")
            and doc["batch"] == batch
            and not state["other_simulators"]
            and state["idle_fraction"] > 0.5
            and state["available_kib"] > 3 * 1024**2
            and state["shm_bytes"] > 2 * 1024**3,
            "Preflight",
        )
        items = [p for p in spec["pairs"] if p["batch"] == batch]
        arms = group(doc["rows"])
        require(
            len(items) == 2
            and arms["hpersist"].keys() == {q["key"] for q in items}
            and set(doc["scenes"])
            == {spec["cases"][q["key"].split("/")[0]]["course"] for q in items}
            and all(
                k not in evidence or evidence[k] == v for k, v in doc["scenes"].items()
            ),
            "Boundary coverage",
        )
        fresh.extend(doc["rows"])
        for item in items:
            k = item["key"]
            require(list(arms) == item["arms"] and k not in pairs, "Comparison group")
            if item["cohort"] == "retrospective":
                ref = old[k]["records"]["hwatch"]
                repeat = old[k]["records"]["hpersist"]
                require(
                    rr.same_motion(repeat, arms["hpersist"][k])
                    and repeat["prefix"] == arms["hpersist"][k]["prefix"],
                    "Reference drift",
                )
            else:
                ref = arms["hwatch"][k]
            prev = arms["hpersist"][k]
            test = arms["hexpire"][k]
            pairs[k] = dict(
                cohort=item["cohort"],
                records=dict(hwatch=ref, hpersist=prev, hexpire=test),
                audit=dict(
                    hwatch=rr.verify_row(ref, "hwatch", ref),
                    hpersist=rr.verify_row(prev, "hpersist", ref),
                    hexpire=verify_expiry(test, ref, prev),
                ),
            )
    return pairs, receipts, fresh


def report():
    pairs, receipts, fresh = load()
    results = {}
    for tag in ("retrospective", "prospective"):
        subset = {k: v for k, v in pairs.items() if v["cohort"] == tag}
        table = rr.score(subset)
        active = {k: v["records"]["hpersist"] for k, v in subset.items()}
        test = {k: v["records"]["hexpire"] for k, v in subset.items()}
        results[tag] = dict(scores=table, vs_latched=compare(active, test))
    return dict(
        analysis=digest(Path(__file__)),
        batches=receipts,
        runs=len(fresh),
        cohorts=results,
        timing=rr.timing_report(fresh)["all"],
        deployment=False,
    )


if __name__ == "__main__":
    doc = report()
    pr.save_once(OUT / "summary.json", doc)
    print(doc["runs"], doc["timing"])
