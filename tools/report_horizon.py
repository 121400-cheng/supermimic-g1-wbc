"""Audit the complete 2^3 design and apply the pre-evaluation SIL acceptance screen."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from horizon_policy import FACTORS
from tools import eval_horizon as ev
from tools.report_stride import FIELDS, SEEDS, compare, wall_ms
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

SCREEN = Path(__file__).with_name("horizon_screen.json")
SCREEN_SHA = "5ddf0dbf62d960134e0455b42d344c5dae6c57852d0250057fe5563f2f259aea"
MATRIX = "7b6c615f3eca42a472b1177db0917c77927bbcb3d736b518388925038583743e"
FACTORS_ORDER = ("uncertainty", "residual", "mpc")


def contrast(pairs, fields):
    result = {k: compare(pairs, k) for k in fields}
    result["n"] = len(pairs)
    result["identical"] = sum(all(a[k] == b[k] for k in ("csv_sha256", "servo_sha256")) for a, b in pairs)
    if "wall" in fields:
        diffs = [a["wall_ms"]-b["wall_ms"] for a, b in pairs if a["passed"] and b["passed"]]
        result["common_pass"] = dict(n=len(diffs), shorter=sum(t < 0 for t in diffs),
                                     longer=sum(t > 0 for t in diffs),
                                     median_delta_ms=median(diffs) if diffs else None)
    return result


def factorial(arms, fields):
    """Four simple effects per factor. Repeated contexts do not add independent routes."""
    names = {bits: arm for arm, bits in FACTORS.items()}
    require(len(names) == 8 and names[0, 0, 0] == "lead", "Changed design")
    result = {}
    for i, factor in enumerate(FACTORS_ORDER):
        pairs, effects = [], []
        for off, bits in FACTORS.items():
            if bits[i]:
                continue
            on = names[bits[:i]+(1,)+bits[i+1:]]
            effects.append(on+"_vs_"+off)
            pairs.extend(zip(arms[on], arms[off], strict=True))
        result[factor] = dict(contexts=effects, **contrast(pairs, fields))
    return result


def paired(rows):
    keys = sorted({r["case"] for r in rows})
    index = {(r["case"], r["actor"]): r for r in rows}
    require(keys and len(index) == len(rows) and set(index) == {(k, a) for k in keys for a in ev.ACTORS},
            "Unmatched or repeated trial")
    for k in keys:
        require(len({tuple(index[k, a][x] for x in ("course", "profile", "scene", "split"))
                     for a in ev.ACTORS}) == 1, "Inconsistent trial")
    is_gap = all(r["scene"] == "gap" for r in rows)
    fields = ("passed", "fall", "stop", "drop") + (("wall", "pit", "clean_pass") if is_gap else ())
    arms = {arm: [index[k, arm+"_"+s] for s in SEEDS for k in keys] for arm in ev.ROLES}
    summary = dict(n=len(keys)*len(SEEDS), groups={}, paired={})
    for arm, trials in arms.items():
        score = summary["groups"][arm] = {k: sum(r[k] for r in trials) for k in fields}
        score["seeds"] = {s: {k: sum(r[k] for r in trials if r["actor"].endswith(s)) for k in fields}
                          for s in SEEDS}
        if is_gap:
            hits = [r["wall_ms"] for r in trials if r["passed"]]
            score["median_wall_ms_on_pass"] = median(hits) if hits else None
    for ref, new in combinations(ev.ROLES, 2):
        pairs = list(zip(arms[new], arms[ref], strict=True))
        summary["paired"][new+"_vs_"+ref] = contrast(pairs, fields)
    if is_gap:
        summary["factorial"] = factorial(arms, fields)
    return summary


def summarize(rows, spec):
    require(len(rows) == 720, "Incomplete trial matrix")
    cases = {c["case"]: c for c in ev.matrix()}
    for r in rows:
        c = cases[r["case"]]
        require(all(r[k] == c[k] for k in ("scene", "course", "split")) and
                r["profile"] == ("noise" if c.get("stress") else c["profile"]), "Mislabeled case")
    result = {}
    for name, s in spec["strata"].items():
        part = [r for r in rows if (r["split"] == "regression") == (name == "regression")
                and (r["profile"] == "noise") == (name == "noise")]
        group = result[name] = {}
        for key in ("gap", "flat", "stairs", "nongap"):
            group[key] = paired([r for r in part if r["scene"] == key or (key == "nongap" and r["scene"] != "gap")])
        require(group["gap"]["n"] == s["gap"] and group["nongap"]["n"] == s["nongap"], "Changed stratum")
        if name != "noise":
            for link in ("clean", "combined"):
                group["gap_"+link] = paired([r for r in part if r["scene"] == "gap" and r["profile"] == link])
    return result


def decide(stats, evidence, spec):
    checks = dict(unchanged_nongap=evidence["nongap_active_frames"] == 0,
                  bounded=evidence["max_deployed_delta_rad"] <= spec["max_addition_rad"],
                  slew=evidence["max_excess_rad"] <= 1e-6 and evidence["max_inner_slew_rad"] <= spec["inner_slew_rad"],
                  coherent=max(evidence[k] for k in ("max_actor_error", "max_onnx_error", "max_target_error_rad",
                               "max_deployed_error_rad")) <= spec["max_action_error"])
    candidates = {}
    for arm in ev.ROLES[2:]:
        tests = {}
        for label, threshold in spec["strata"].items():
            group = stats[label]
            for ref in spec["reference"]:
                pair = arm+"_vs_"+ref
                effect = group["gap"]["paired"][pair]
                tests[label+"_vs_"+ref] = dict(
                    nongap=group["nongap"]["paired"][pair]["identical"] == group["nongap"]["n"],
                    passed=effect["passed"]["net"] >= spec["minimum_pass_net"],
                    falls=effect["fall"]["net"] <= spec["maximum_fall_net"],
                    stops=effect["stop"]["net"] <= spec["maximum_stop_net"],
                    clean=effect["clean_pass"]["net"] >= threshold["min_clean_net"])
        candidates[arm] = dict(comparisons=tests, meets_screen=all(checks.values()) and
                               all(all(v.values()) for v in tests.values()))
    return dict(scope=spec["scope"], promote=False, checks=checks, candidates=candidates,
                further_validation=[k for k, v in candidates.items() if v["meets_screen"]])


def run(root, out):
    from tools.check_horizon import summarize as summarize_replay

    def read(path):
        return json.loads(path.read_bytes())

    check(SCREEN, SCREEN_SHA)
    spec = read(SCREEN)
    folder = root/"eval"
    doc, proof = read(folder/"summary.json"), read(root/"audit.json")
    check(folder/"matrix.json", MATRIX)
    check(folder/"summary.json", proof["summary_sha256"])
    rows = doc["episodes"]
    require(doc["complete"] and proof["native_regenerated"] and proof["matrix_sha256"] == MATRIX == doc["matrix_sha256"]
            and proof["episodes"] == len(rows) == 720 and proof["regression_matches"] == doc["regression_matches"] == 64
            and sum(r["ticks"] for r in rows) == proof["ticks"] and set(proof["actors"]) == ev.ACTORS == set(doc["models"]),
            "Incomplete native proof")
    ev.stride.old.audit.check_order(rows, ev.ACTORS, ev.matrix())
    require(ev.aggregate(rows, ev.matrix()) == (doc["stats"], doc["paired"]), "Inconsistent scores")
    replay = read(out/"replay.json")
    wanted = {(r["actor"], r["case"]) for r in rows if r["split"] == "holdout" and not r["actor"].startswith("base_")}
    require(replay["matrix_sha256"] == MATRIX and replay["summary_sha256"] == proof["summary_sha256"]
            and replay["overall"]["episodes"] == len(replay["episodes"]) == len(wanted) == 384
            and {(r["actor"], r["case"]) for r in replay["episodes"]} == wanted
            and summarize_replay(replay["episodes"]) == replay["overall"], "Incomplete replay")
    for actor, data in doc["models"].items():
        file = folder/data["relative_path"]
        check(file, data["sha256"])
        if actor not in ev.BASES:
            manifest = read(file.parent/"manifest.json")
            arm, seed = actor.split("_")
            require(data["sha256"] == manifest["sha256"] and manifest["factors"] == list(FACTORS[arm])
                    and manifest["residual_sha256"] == read(out/"residual.json")["models"][seed]["sha256"]
                    and manifest["risk_sha256"] == read(out/"uncertainty.json")["sha256"], "Changed candidate")
            check(out/"impulse.json", manifest["impulse_sha256"])
            check(Path("horizon_policy.py"), manifest["controller_sha256"])
    for row in rows:
        if row["scene"] == "gap":
            row["wall_ms"] = wall_ms(folder, row)
        if row.get("stress"):
            row["profile"] = "noise"
    stats = summarize(rows, spec)
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"summary.json", dict(audit=proof, stats=stats, factors=FACTORS, factor_order=FACTORS_ORDER,
               models={a: m["sha256"] for a, m in doc["models"].items()}))
    result = decide(stats, replay["overall"], spec)
    result.update(screen=spec, sha256={name: sha(out/name) for name in
                  ("scores.csv", "summary.json", "residual.json", "uncertainty.json", "impulse.json", "replay.json")})
    write_json(out/"decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-horizon"))
    parser.add_argument("--require-gain", action="store_true")
    args = parser.parse_args()
    result = run(args.root, args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("candidates", "screen", "sha256")}))
    if args.require_gain and not result["further_validation"]:
        raise SystemExit(2)
