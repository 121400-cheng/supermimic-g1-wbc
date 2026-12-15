"""Screen the fixed fusion estimator against Step and Base, preserving paired gains and losses."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from tools import eval_fusion as ev
from tools.report_stride import compare, FIELDS, SEEDS, wall_ms
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ARMS = ("base", "step", "fusion")
REFS = ("base", "step")


def paired(rows):
    ids = sorted({r["case"] for r in rows})
    lookup = {(r["actor"], r["case"]): r for r in rows}
    require(ids and len(lookup) == len(rows) and set(lookup) == {(a, c) for a in ev.ACTORS for c in ids},
            "Missing or duplicate trial")
    for case in ids:
        require(len({tuple(lookup[a, case][k] for k in ("course", "scene", "split", "profile", "seed",
                                                        "speed_cm_s")) for a in ev.ACTORS}) == 1, "Unmatched trial")
    arms = {a: [lookup[a+"_"+s, c] for s in SEEDS for c in ids] for a in ARMS}
    gap = all(r["scene"] == "gap" for r in rows)
    metrics = ["passed", "fall", "stop", "drop"] + (["clean_pass", "wall", "pit"] if gap else [])
    result = dict(n=len(ids)*len(SEEDS), groups={}, paired={})
    for name, group in arms.items():
        info = result["groups"][name] = {k: sum(r[k] for r in group) for k in metrics}
        info["by_seed"] = {s: {k: sum(r[k] for r in group if r["actor"].endswith(s)) for k in metrics}
                           for s in SEEDS}
        if gap:
            times = [r["wall_ms"] for r in group if r["passed"]]
            info["median_wall_ms_on_pass"] = median(times) if times else None
    for ref in REFS:
        pairs = list(zip(arms["fusion"], arms[ref], strict=True))
        change = result["paired"]["fusion_vs_"+ref] = {k: compare(pairs, k) for k in metrics}
        change["identical"] = sum(all(a[k] == b[k] for k in ("csv_sha256", "servo_sha256")) for a, b in pairs)
        if gap:
            common = [(a, b) for a, b in pairs if a["passed"] and b["passed"]]
            diffs = [a["wall_ms"]-b["wall_ms"] for a, b in common]
            change["both_passed"] = dict(n=len(common), shorter=sum(t < 0 for t in diffs),
                                         longer=sum(t > 0 for t in diffs),
                                         median_wall_delta_ms=median(diffs) if diffs else None)
    return result


def summarize(rows):
    result = {}
    for label, split, noisy in (("regression", "regression", False), ("primary", "holdout", False),
                                 ("noise", "holdout", True)):
        part = [r for r in rows if r["split"] == split and (r["profile"] == "noise") == noisy]
        for scene in ("gap", "stairs", "flat", "nongap"):
            group = [r for r in part if r["scene"] == scene or (scene == "nongap" and r["scene"] != "gap")]
            result[scene+"_"+label] = paired(group)
        if not noisy:
            for link in ("clean", "combined"):
                result["gap_"+label+"_"+link] = paired([r for r in part if r["scene"] == "gap"
                                                         and r["profile"] == link])
    return result


def decide(stats, replay):
    checks = dict(nongap_inactive=replay["nongap_active_frames"] == 0,
                  correction_bounded=replay["max_deployed_delta_rad"] <= .1401,
                  action_match=max(replay[k] for k in ("max_actor_error", "max_target_error_rad",
                                   "max_composition_error_rad", "max_deployed_error_rad")) <= 1.e-4)
    performance = {}
    for label in ("regression", "primary", "noise"):
        nongap = stats["nongap_"+label]
        for ref in REFS:
            pair = "fusion_vs_"+ref
            change = stats["gap_"+label]["paired"][pair]
            key = label+"_"+pair
            checks[key+"_identical_nongap"] = nongap["paired"][pair]["identical"] == nongap["n"]
            performance[key] = dict(pass_not_lower=change["passed"]["net"] >= 0,
                                    falls_not_higher=change["fall"]["net"] <= 0,
                                    clean_gain=change["clean_pass"]["net"] >= int(label == "primary"))
    passed = all(checks.values()) and all(all(c.values()) for c in performance.values())
    return dict(scope="simulation_only", checks=checks, performance=performance, meets_screen=passed,
                recommendation="further_simulation" if passed else "retain_reference", promote=False)


def run(root, out):
    def read(path):
        return json.loads(path.read_bytes())

    folder = root/"eval"
    proof = read(root/"audit.json")
    doc = read(folder/"summary.json")
    check(folder/"summary.json", proof["summary_sha256"])
    check(folder/"matrix.json", proof["matrix_sha256"])
    matrix = read(folder/"matrix.json")["protocol"]
    rows = doc["episodes"]
    require(proof["native_regenerated"] and proof["episodes"] == len(rows) == 240 and doc["complete"]
            and proof["matrix_sha256"] == doc["matrix_sha256"] and matrix["cases"] == ev.matrix()
            and proof["ticks"] == sum(r["ticks"] for r in rows)
            and set(proof["actors"]) == set(doc["models"]) == ev.ACTORS
            and proof["regression_matches"] == doc["regression_matches"] == 64, "Incomplete native audit")
    ev.stride.old.audit.check_order(rows, ev.ACTORS, matrix["cases"])
    require(ev.aggregate(rows, matrix["cases"]) == (doc["stats"], doc["paired"]), "Changed results")
    replay = read(out/"replay.json")
    packet = read(out/"packet.json")
    check(out/"targets.csv", replay["targets_sha256"])
    expected = {(r["actor"], r["case"]) for r in rows if r["split"] == "holdout"
                and not r["actor"].startswith("base_")}
    require(replay["summary_sha256"] == proof["summary_sha256"] and replay["matrix_sha256"] == doc["matrix_sha256"]
            and replay["overall"]["episodes"] == len(replay["episodes"]) == len(expected) == 96
            and {(r["actor"], r["case"]) for r in replay["episodes"]} == expected, "Mismatch in replay coverage")
    require(packet["passed"] and packet["bit_exact"] == ["obs", "raw_action", "q_des"]
            and packet["hashes"]["libg1_controller.so"] == matrix["hashes"]["libg1_controller.so"]
            and all(packet["actors"][a]["model_sha256"] == doc["models"][a]["sha256"]
                    and packet["actors"][a]["rejected_contracts"] == ["missing", "wrong"]
                    for a in ("fusion_s1", "fusion_s2")), "Different control path")
    for r in rows:
        if r["scene"] == "gap":
            r["wall_ms"] = wall_ms(folder, r)
        if r.get("stress"):
            r["profile"] = "noise"
    stats = summarize(rows)
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"summary.json", dict(audit=proof, stats=stats))
    decision = decide(stats, replay["overall"])
    files = ("scores.csv", "summary.json", "replay.json", "targets.csv", "packet.json")
    decision.update(summary_sha256=proof["summary_sha256"], sha256={f: sha(out/f) for f in files})
    write_json(out/"decision.json", decision)
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    p.add_argument("--out", type=Path, default=Path("review/g1-fusion"))
    p.add_argument("--require-gain", action="store_true")
    args = p.parse_args()
    result = run(args.root, args.out)
    print(json.dumps(result, indent=2))
    if args.require_gain and not result["meets_screen"]:
        raise SystemExit(2)
