"""Check Bridge SIL receipts, recompute all paired screens, and export scores."""

from pathlib import Path
from collections import Counter
import argparse
import csv
import io
import json
from hashlib import sha256
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review/g1-bridge"
PANELS = {"fresh": 420, "repeat": 400, "old": 240, "near": 64, "conditional": 120}
PHYSICAL = ("csv_sha256", "servo_sha256", "drive_sha256", "pose_sha256")
COLUMNS = "case group actor ticks passed clean_pass fall stop wall pit end_x_m plans rx_ticks above950 after_max window_rmse window_knee pose_sha256".split()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def verify_sources(sources):
    for name, h in sources.items():
        # The simulation records __file__ from its original Linux checkout.
        if name.endswith(("/tools/eval_bridge.py", "/tools/bridge_conditional.py")):
            name = "tools/" + Path(name).name
        p = ROOT / name
        require(
            not Path(name).is_absolute() and ".." not in p.parts and digest(p) == h,
            "Changed " + name,
        )


def key(row):
    return row["case"] + "/" + row["actor"].rsplit("_", 1)[1]


def group(rows):
    candidates = {}
    for r in rows:
        arm = r["actor"].rsplit("_", 1)[0]
        g = candidates.setdefault(arm, {})
        require(key(r) not in g, "Duplicate episode")
        g[key(r)] = r
    require(bool(candidates), "Empty panel")
    expected = next(iter(candidates.values())).keys()
    require(all(g.keys() == expected for g in candidates.values()), "Unpaired episodes")
    return candidates


def compare(base, trial):
    require(base and base.keys() == trial.keys(), "Bad pairing")
    common = [
        k for k in base if None not in (base[k]["window_rmse"], trial[k]["window_rmse"])
    ]
    diff = [trial[k]["window_rmse"] - base[k]["window_rmse"] for k in common]

    def new(metric, positive):
        return sorted(
            k
            for k in base
            if bool(trial[k][metric]) == positive and bool(base[k][metric]) != positive
        )

    loss = new("passed", False)
    clean_loss = new("clean_pass", False)
    fall = new("fall", True)
    stop = new("stop", True)
    jumps = sum(trial[k]["above950"] - base[k]["above950"] for k in base)
    delta = mean(diff) if diff else None
    changed = sum(
        any(trial[k][field] != base[k][field] for field in PHYSICAL) for k in base
    )
    gate = (
        not (loss or clean_loss or fall or stop)
        and jumps <= 0
        and delta is not None
        and delta <= 0
    )
    return dict(
        n=len(base),
        changed=changed,
        gained=new("passed", True),
        lost=loss,
        clean_lost=clean_loss,
        clean_gained=new("clean_pass", True),
        new_fall=fall,
        avoided_fall=new("fall", False),
        new_stop=stop,
        paired=len(diff),
        rmse_delta_mrad=delta,
        improved=sum(x < 0 for x in diff),
        jump_delta=jumps,
        screen=gate,
    )


def summarize(rows):
    arms = group(rows)
    totals = {}
    pairs = {}
    for name, table in arms.items():
        requests = [q for r in table.values() for q in r["requests"]]
        totals[name] = dict(
            n=len(table),
            **{
                k: sum(r[k] for r in table.values())
                for k in ("passed", "clean_pass", "fall", "stop", "above950", "plans")
            },
            requests=len(requests),
            leads_ms=dict(Counter(str(q["lead"]) for q in requests)),
        )
        if name in ("defer", "pulse"):
            continue
        pairs[name] = {
            a: compare(arms[a], table) for a in ("defer", "pulse") if a in arms
        }
    return dict(totals=totals, vs=pairs)


def verify_panel(name, doc):
    p = doc["protocol"]
    raw = (json.dumps(p, indent=2, allow_nan=False) + "\n").encode()
    require(sha256(raw).hexdigest() == doc["protocol_sha256"], "Changed protocol")
    verify_sources(p["sources" if name == "conditional" else "source"])
    rows = doc["rows"]
    expected = {
        (c["case"], c["group"], arm + "_" + seed)
        for arm in p["arms"]
        for seed in p["seeds"]
        for c in p["cases"]
    }
    require(
        len(rows) == len(expected) == PANELS[name]
        and expected == {(r["case"], r["group"], r["actor"]) for r in rows},
        "Missing episode " + name,
    )
    for r in rows:
        require(
            0 < r["ticks"] <= 3500
            and r["plans"] <= len(r["requests"])
            and (r["window_rmse"] is None or 0 <= r["window_rmse"] < 1e5),
            "Bad trial",
        )
        if name == "conditional":
            require(all(e["age"] == 6 or e["reason"] for e in r["events"]), "Late plan")
        else:
            require(
                sum(e["drop"] == 0 for e in r["requests"]) == r["plans"],
                "Request balance",
            )
    if name in ("near", "repeat", "old"):
        old = read_parent({"near": "local", "repeat": "routes", "old": "async"}[name])
        for r in rows:
            if r["actor"].rsplit("_", 1)[0] in ("pulse", "defer"):
                ref = old[r["actor"], r["case"]]
                require(
                    r["parity"] and all(r[k] == ref[k] for k in PHYSICAL),
                    "Historical divergence",
                )
    return {
        tag: summarize([r for r in rows if not tag or r["group"] == tag])
        for tag in ["", *sorted({r["group"] for r in rows})]
    }


def read_parent(name):
    f = OUT.parent / "g1-pulse" / (name + ".json")
    return {(r["actor"], r["case"]): r for r in json.loads(f.read_bytes())["rows"]}


def verify_tail(row, base):
    require(
        row["actor"] == "brtail_" + base["actor"][-2:]
        and row["group"] == base["group"]
        and key(row) == key(base)
        and row["posted"] == len(row["requests"])
        and 0 < row["ticks"] <= 3500
        and sum(e["reason"] == 0 for e in row["events"]) == row["plans"]
        and all(e["age"] == 6 or e["reason"] for e in row["events"]),
        "Invalid conditional trial",
    )
    for q in row["requests"]:
        lo, hi, holds, recent, last = q["ack"]
        require(
            0 <= lo <= hi <= 24
            and 0 <= last <= 24
            and 0 <= recent <= min(4, holds)
            and holds <= 16,
            "Invalid echo",
        )
        expected = 0 if hi - lo >= 6 and last >= 14 and recent >= 2 else 6
        require(q["lead"] == expected, "Inconsistent lead")
    if all(q["lead"] == 6 for q in row["requests"]):
        require(all(row[x] == base[x] for x in PHYSICAL), "Untriggered drift")


def tail_history(staging, writer):
    replay = read("backtest")
    verify_sources(replay["sources"])
    sizes = {"old": 80, "near": 16, "repeat": 48, "fresh": 30}
    require(
        replay["native"] == staging["conditional"]["protocol"]["native"]
        and {k: len(v) for k, v in replay["rows"].items()} == sizes,
        "Backtest coverage",
    )
    extra = staging["conditional"]["historical"]
    records = []
    scores = {}
    for name, added in replay["rows"].items():
        base = group(staging[name]["rows"])["pulse"]
        trials = added + [r for r in extra if key(r) in base]
        cohort = [*base.values(), *trials]
        scores[name] = summarize(cohort)
        for r in trials:
            verify_tail(r, base[key(r)])
        records.extend(cohort)
        for r in added:
            writer.writerow(["backtest_" + name, *[r[k] for k in COLUMNS]])
    result = summarize(records)
    require(result["totals"]["brtail"]["n"] == 216, "Missing control")
    held = group(staging["conditional"]["rows"])
    require(
        not held["pulse"].keys() & group(records)["pulse"].keys(), "Holdout overlap"
    )
    for k, row in held["brtail"].items():
        verify_tail(row, held["pulse"][k])
    return dict(overall=result, groups=scores), sum(sizes.values())


def triggered(row):
    return any(
        hi - lo >= 6 and last >= 14 and recent >= 2
        for lo, hi, _, recent, last in (q["ack"] for q in row["requests"])
    )


def phase_stats(data):
    verify_sources(data["sources"])
    reference = [
        r
        for name in PANELS
        for r in read(name)["rows"]
        if r["actor"].startswith(("pulse_", "brtail_"))
    ]
    reference.extend(read("conditional")["historical"])
    for rows in read("backtest")["rows"].values():
        reference.extend(rows)
    original = group(reference)
    targets = {k for k, r in original["pulse"].items() if triggered(r)}
    arms = group(data["rows"])
    require(
        set(arms) == {"pulse", "brtail", "brfirst", "brlater"}
        and len(targets) == 32
        and targets == arms["pulse"].keys(),
        "Triggered coverage",
    )
    for name in ("pulse", "brtail"):
        for k, r in arms[name].items():
            require(all(r[x] == original[name][k][x] for x in PHYSICAL), "Phase drift")
    verify_phase_choices(arms)
    return summarize(data["rows"])


def verify_phase_choices(arms):
    for arm, table in arms.items():
        for k, r in table.items():
            require(
                r["posted"] == len(r["requests"])
                and all(e["age"] == 6 or e["reason"] for e in r["events"]),
                "Phase timing",
            )
            for j, q in enumerate(r["requests"]):
                selected = (
                    arm == "brtail"
                    or (arm == "brfirst" and j == 0)
                    or (arm == "brlater" and j > 0)
                )
                require(
                    q["lead"]
                    == (0 if selected and triggered(dict(requests=[q])) else 6),
                    "Phase lead",
                )
            if all(q["lead"] == 6 for q in r["requests"]):
                require(
                    all(r[x] == arms["pulse"][k][x] for x in PHYSICAL),
                    "Inactive phase drift",
                )


def jitter_stats(doc, phase):
    protocol = doc["protocol"]
    raw = (json.dumps(protocol, indent=2, allow_nan=False) + "\n").encode()
    require(
        sha256(raw).hexdigest() == doc["protocol_sha256"]
        and protocol["native"] == phase["native"],
        "Jitter design",
    )
    verify_sources(protocol["sources"])
    arms = group(doc["rows"])
    require(
        set(arms) == {"pulse", "brtail", "brfirst", "brlater"}
        and len(doc["rows"]) == 96,
        "Seed coverage",
    )
    keys = set()
    groups = {}
    for name, width in [("repeat", 246), ("near", 250)]:
        prior = read(name)["protocol"]
        base = next(
            c for c in prior["cases"] if c["case"] == f"gap{width}_offset99_v82_jitter"
        )
        route = base["course"]
        require(protocol["scenes"][route] == prior["scenes"][route], "Seed geometry")
        subset = set()
        for seed in range(953641, 953647):
            flags = list(base["flags"])
            flags[flags.index("--seed") + 1] = str(seed)
            case = base["case"] + f"_r{seed}"
            require(
                dict(base, case=case, seed=seed, flags=flags) in protocol["cases"],
                "Changed seed",
            )
            subset.update(case + "/" + s for s in ("s1", "s2"))
        keys.update(subset)
        groups[route] = summarize([r for r in doc["rows"] if key(r) in subset])
    require(
        keys == arms["pulse"].keys() and len(protocol["cases"]) == 12, "Unmatched seed"
    )
    verify_phase_choices(arms)
    return dict(overall=summarize(doc["rows"]), groups=groups)


def generate():
    staging = {}
    csvdata = io.StringIO()
    writer = csv.writer(csvdata, lineterminator="\n")
    writer.writerow(["suite", *COLUMNS])
    panels = {}
    for name in PANELS:
        d = read(name)
        staging[name] = d
        stats = verify_panel(name, d)
        panels[name] = dict(overall=stats.pop(""), groups=stats)
        for r in d["rows"]:
            writer.writerow([name, *[r[k] for k in COLUMNS]])
    extra = staging["conditional"]["historical"]
    require(
        len(extra) == 42 and len({key(r) for r in extra}) == 42,
        "Conditional replay size",
    )
    fresh = group(staging["fresh"]["rows"])
    repeat = group(staging["repeat"]["rows"])
    oldkeys = {key(r) for r in extra}
    ref = [
        r
        for arm, records in fresh.items()
        for k, r in records.items()
        if k in oldkeys and arm in ("pulse", "defer", "brtrim")
    ]
    ref.extend(
        r
        for arm, records in repeat.items()
        for k, r in records.items()
        if k in oldkeys and arm in ("pulse", "defer", "brtrim")
    )
    panels["additional"] = summarize(ref + extra)
    for row in extra:
        writer.writerow(["additional", *[row[k] for k in COLUMNS]])
    panels["tail_history"], added = tail_history(staging, writer)
    for arm in ("brtrim", "brdrive", "brmix", "bridge"):
        for tag in ("primary", "fixed", "dynamic"):
            require(
                not panels["fresh"]["groups"][tag]["vs"][arm]["pulse"]["changed"],
                "Non-jitter drift",
            )
    phase = read("phase")
    panels["phase"] = dict(overall=phase_stats(phase))
    for row in phase["rows"]:
        writer.writerow(["phase", *[row[k] for k in COLUMNS]])
    jitter = read("jitter")
    panels["jitter"] = jitter_stats(jitter, phase)
    for row in jitter["rows"]:
        writer.writerow(["jitter", *[row[k] for k in COLUMNS]])
    doc = read("transfer")
    require(
        doc["source"] == digest(OUT / "fresh.json")
        and doc["model"] == digest(OUT / "contact-model.json")
        and doc["shadow_only"]
        and doc["runner"] == digest(ROOT / "tools/bridge_replay.py")
        and doc["extraction"] == digest(ROOT / "tools/bridge_contact_fresh.py"),
        "Stale transfer",
    )
    windows = doc["metrics"]["windows"]
    expected = Counter(
        {
            (r["actor"], r["case"]): r["plans"]
            for r in staging["fresh"]["rows"]
            if r["actor"].rsplit("_", 1)[0] in doc["actors"]
        }
    )
    require(
        len(expected) == doc["episodes"] == 140
        and len(windows) == doc["matched_windows"]
        and Counter((r["actor"], r["case"]) for r in windows) == expected
        and len({(r["actor"], r["case"], r["t"]) for r in windows}) == len(windows),
        "Window coverage",
    )
    require(read("contact")["model_sha256"] == doc["model"], "Mismatched weights")
    wall = read("wall")
    require(
        wall["parent"] == doc["source"]
        and wall["native"] == staging["fresh"]["protocol"]["native"]
        and wall["source"] == digest(ROOT / "tools/bridge_wall.py")
        and len(wall["rows"]) == 10,
        "Wall campaign",
    )
    live = group(wall["rows"])
    require(
        set(live) == {"worker", "brworker"}
        and all(r["case"].endswith("_stress") for r in wall["rows"]),
        "Live pairing",
    )
    for arm, episodes in live.items():
        for metric, timings in wall["timing_us"][arm].items():
            require(
                timings["n"] == sum(r["ticks"] for r in episodes.values())
                and timings["over"]
                == sum(r["timing_us"][metric]["over"] for r in episodes.values()),
                "Live timing",
            )
    for row in wall["rows"]:
        require(
            all(
                not x.get("admit") or max(x["age_ms"], x["wall_ms"]) <= 10
                for x in row["requests"]
            ),
            "Late adoption",
        )
    for name in ("drive", "drive_relief"):
        verify_sources(read(name)["sources"])
    verify_sources(read("hold")["source_sha256"])
    files = [
        *PANELS,
        "backtest",
        "phase",
        "jitter",
        "transfer",
        "wall",
        "contact",
        "contact-model",
        "drive",
        "drive_relief",
        "drive_events",
        "hold",
    ]
    summary = dict(
        schema=1,
        default_enabled=False,
        logical_trials=sum(PANELS.values())
        + len(extra)
        + added
        + len(phase["rows"])
        + len(jitter["rows"]),
        wall_trials=len(wall["rows"]),
        replayed=doc["episodes"],
        evidence={k: digest(OUT / (k + ".json")) for k in files},
        panels=panels,
    )
    return {
        "summary.json": (
            json.dumps(summary, allow_nan=False, indent=2) + "\n"
        ).encode(),
        "scores.csv": csvdata.getvalue().encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for key, data in generate().items():
        f = OUT / key
        if args.verify:
            require(data == f.read_bytes(), "Changed " + key)
        else:
            f.write_bytes(data)
        print(f, digest(f))


if __name__ == "__main__":
    main()
