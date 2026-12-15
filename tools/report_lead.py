"""Pair the four landing arms with the control and apply the fixed offline screen."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from tools import eval_lead as ev
from tools.report_stride import FIELDS, SEEDS, compare, wall_ms
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

SCREEN = Path(__file__).with_name("lead_screen.json")
MATRIX = "255a78f5b4581a94fc83b6f6f19f432d7807ff51c27922bd73e656b347d298b9"


def paired(rows):
    keys = sorted({r["case"] for r in rows})
    index = {(r["case"], r["actor"]): r for r in rows}
    require(keys and len(index) == len(rows) and set(index) == {(k, a) for k in keys for a in ev.ACTORS},
            "Unmatched or repeated trial")
    for k in keys:
        require(len({tuple(index[k, a][x] for x in ("course", "profile", "scene", "split"))
                     for a in ev.ACTORS}) == 1, "Inconsistent trial")
    is_gap = all(r["scene"] == "gap" for r in rows)
    metrics = ("passed", "fall", "stop", "drop") + (("wall", "pit", "clean_pass") if is_gap else ())
    arms = {arm: [index[k, arm+"_"+s] for s in SEEDS for k in keys] for arm in ev.ROLES}
    summary = dict(n=len(keys)*len(SEEDS), groups={}, paired={})
    for arm, trials in arms.items():
        score = summary["groups"][arm] = {k: sum(r[k] for r in trials) for k in metrics}
        score["seeds"] = {s: {k: sum(r[k] for r in trials if r["actor"].endswith(s)) for k in metrics}
                          for s in SEEDS}
        if is_gap:
            hits = [r["wall_ms"] for r in trials if r["passed"]]
            score["median_wall_ms_on_pass"] = median(hits) if hits else None
    for reference, candidate in combinations(ev.ROLES, 2):
        pairs = list(zip(arms[candidate], arms[reference], strict=True))
        change = summary["paired"][candidate+"_vs_"+reference] = {k: compare(pairs, k) for k in metrics}
        change["identical"] = sum(all(a[k] == b[k] for k in ("csv_sha256", "servo_sha256")) for a, b in pairs)
        if is_gap:
            diffs = [a["wall_ms"]-b["wall_ms"] for a, b in pairs if a["passed"] and b["passed"]]
            change["common_pass"] = dict(n=len(diffs), shorter=sum(t < 0 for t in diffs),
                                         longer=sum(t > 0 for t in diffs),
                                         median_delta_ms=median(diffs) if diffs else None)
    return summary


def summarize(rows, spec):
    require(len(rows) == 400, "Incomplete trial matrix")
    result = {}
    for name, s in spec["strata"].items():
        part = [r for r in rows if r["split"] == s["split"] and (r["profile"] == "noise") == s["noise"]]
        group = result[name] = {}
        for key in ("gap", "flat", "stairs", "nongap"):
            sub = [r for r in part if r["scene"] == key or (key == "nongap" and r["scene"] != "gap")]
            group[key] = paired(sub)
        require(group["gap"]["n"] == s["expected_gaps"] and group["nongap"]["n"] == s["expected_nongap"],
                "Changed stratum size")
        if not s["noise"]:
            for link in ("clean", "combined"):
                group["gap_"+link] = paired([r for r in part if r["scene"] == "gap" and r["profile"] == link])
    return result


def decide(stats, evidence, spec):
    rules = spec["rules"]
    checks = dict(unchanged_nongap=evidence["nongap_active_frames"] == 0,
                  bounded=evidence["max_deployed_delta_rad"] <= rules["max_delta_rad"],
                  lead_bounded=evidence["max_assist_rad"] <= rules["max_lead_rad"],
                  coherent=max(evidence[k] for k in ("max_actor_error", "max_onnx_error", "max_target_error_rad",
                               "max_deployed_error_rad")) <= rules["max_target_error_rad"])
    results = {}
    for arm in spec["candidates"]:
        tests = {}
        for label, group in stats.items():
            for ref in spec["references"]:
                pair = arm+"_vs_"+ref
                effect = group["gap"]["paired"][pair]
                tests[label+"_vs_"+ref] = dict(
                    nongap=group["nongap"]["paired"][pair]["identical"] == group["nongap"]["n"],
                    passed=effect["passed"]["net"] >= rules["min_pass_net"],
                    falls=effect["fall"]["net"] <= rules["max_fall_net"],
                    stops=effect["stop"]["net"] <= rules["max_stop_net"],
                    clean=effect["clean_pass"]["net"] >= spec["strata"][label]["min_clean_net"])
        results[arm] = dict(comparisons=tests, meets_screen=all(checks.values()) and
                            all(all(v.values()) for v in tests.values()))
    assist = {}
    for pair in spec["compensation"]["pairs"]:
        effects = {s: group["gap"]["paired"][pair] for s, group in stats.items()}

        def gain(e, k):
            return e[k]["net"] * (-1 if k in ("fall", "stop") else 1)

        stable = all(gain(e, k) >= 0 for e in effects.values()
                     for k in spec["compensation"]["require_noninferior_in_all_strata"])
        better = any(gain(effects["primary"], k) > 0
                     for k in spec["compensation"]["require_primary_improvement_in_at_least_one"])
        assist[pair] = dict(stable=stable, primary_gain=better, supported=stable and better and all(checks.values()))
    return dict(scope="simulation_only", common=checks, candidates=results, compensation=assist,
                further_validation=[k for k, g in results.items() if g["meets_screen"]],
                promote=False, default="base")


def meaningful_requests(events):
    """Report the 10 mrad subset separately so small probability tails cannot dominate counts."""
    selected = [e for e in events if abs(float(e["correction_rad"])) >= .010]
    valid = [e for e in selected if e["valid"] == "True"]
    loaded = [e for e in valid if e["load_ms"]]
    strong = [e for e in selected if abs(float(e["assist_rad"])) >= .005]
    def mae(field):
        return sum(abs(float(e[field])) for e in loaded)/len(loaded) if loaded else None

    return dict(feet=len(selected), assisted_5mrad=len(strong),
                already_loaded=sum(e["loaded"] == "True" for e in selected),
                valid=len(valid), landings=len(loaded), no_load=len(valid)-len(loaded),
                late_20ms=sum(int(e["load_ms"]) <= 20 for e in loaded),
                x_mae_mm=mae("x_error_mm"), phase100_mae_mm=mae("phase100_error_mm"),
                median_load_ms=median(int(e["load_ms"]) for e in loaded) if loaded else None)


def run(root, out):
    def read(path):
        return json.loads(path.read_bytes())

    spec = read(SCREEN)
    folder = root/"eval"
    doc, proof = read(folder/"summary.json"), read(root/"audit.json")
    check(folder/"matrix.json", MATRIX)
    check(folder/"summary.json", proof["summary_sha256"])
    rows = doc["episodes"]
    require(doc["complete"] and proof["native_regenerated"] and proof["matrix_sha256"] == MATRIX == doc["matrix_sha256"]
            and proof["episodes"] == len(rows) == 400 and proof["regression_matches"] == doc["regression_matches"] == 64
            and sum(r["ticks"] for r in rows) == proof["ticks"] and set(proof["actors"]) == ev.ACTORS == set(doc["models"]),
            "Incomplete native proof")
    ev.stride.old.audit.check_order(rows, ev.ACTORS, ev.matrix())
    require(ev.aggregate(rows, ev.matrix()) == (doc["stats"], doc["paired"]), "Inconsistent scores")
    replay = read(out/"replay.json")
    check(out/"targets.csv", replay["targets_sha256"])
    wanted = {(r["actor"], r["case"]) for r in rows if r["split"] == "holdout" and not r["actor"].startswith("base_")}
    require(replay["matrix_sha256"] == MATRIX and replay["summary_sha256"] == proof["summary_sha256"]
            and replay["overall"]["episodes"] == len(replay["episodes"]) == len(wanted) == 192 and
            {(r["actor"], r["case"]) for r in replay["episodes"]} == wanted, "Incomplete replay")
    for actor, data in doc["models"].items():
        file = folder/data["relative_path"]
        check(file, data["sha256"])
        if actor not in ev.BASES:
            manifest = read(file.parent/"manifest.json")
            require(data["sha256"] == manifest["sha256"], "Model digest changed")
            for name in ("fit", "servo"):
                check(out/(name+".json"), manifest[name+"_sha256"])
    for row in rows:
        if row["scene"] == "gap":
            row["wall_ms"] = wall_ms(folder, row)
        if row.get("stress"):
            row["profile"] = "noise"
    stats = summarize(rows, spec)
    with (out/"targets.csv").open(encoding="utf-8", newline="") as f:
        targets = list(csv.DictReader(f))
    require(len(targets) == replay["overall"]["reach_feet"], "Missing foot decisions")
    active = {arm+"_"+split: meaningful_requests([e for e in targets if e["actor"].startswith(arm+"_")
                                                 and (e["profile"] == "noise") == (split == "noise")])
              for arm in ev.ROLES[1:] for split in ("primary", "noise")}
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"summary.json", dict(audit=proof, stats=stats, requests_10mrad=active,
               models={a: m["sha256"] for a, m in doc["models"].items()}))
    result = decide(stats, replay["overall"], spec)
    result.update(screen=spec, sha256={name: sha(out/name) for name in
                  ("scores.csv", "summary.json", "fit.json", "servo.json", "targets.csv", "replay.json")})
    write_json(out/"decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_lead"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-lead"))
    parser.add_argument("--require-gain", action="store_true")
    args = parser.parse_args()
    result = run(args.root, args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("candidates", "screen", "sha256")}))
    if args.require_gain and not result["further_validation"]:
        raise SystemExit(2)
