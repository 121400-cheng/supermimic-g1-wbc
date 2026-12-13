"""Pair three STEP arms by seed and frozen scenario. Require native replay and stress evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from tools import eval_step
from tools.check_step import MATRIX
from tools.report_stride import FIELDS, SEEDS, compare, wall_ms
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ARMS = ("base","lift","step")
PAIRS = (("step","lift"),("lift","base"),("step","base"))


def paired(rows):
    keys = sorted({r["case"] for r in rows})
    lookup = {(r["actor"],r["case"]):r for r in rows}
    require(keys and len(lookup)==len(rows) and set(lookup)=={(a,k) for a in eval_step.ACTORS for k in keys},
            "Incomplete or duplicated case")
    for k in keys:
        require(len({(lookup[a,k]["course"],lookup[a,k]["split"],lookup[a,k]["scene"],lookup[a,k]["profile"])
                     for a in eval_step.ACTORS})==1, "Unmatched cases")
    gap = all(r["scene"]=="gap" for r in rows)
    metrics = ["passed","fall","stop","drop"]+(["clean_pass","wall","pit"] if gap else [])
    arms = {a:[lookup[f"{a}_{s}",k] for s in SEEDS for k in keys] for a in ARMS}
    result = dict(n=len(keys)*2,groups={},paired={})
    for name,group in arms.items():
        info = result["groups"][name] = {k:sum(r[k] for r in group) for k in metrics}
        info["by_seed"] = {s:{k:sum(r[k] for r in group if r["actor"].endswith(s)) for k in metrics}
                           for s in SEEDS}
        if gap:
            good = [r["wall_ms"] for r in group if r["passed"]]
            info["median_wall_ms_on_pass"] = median(good) if good else None
    for a,b in PAIRS:
        pairs = list(zip(arms[a],arms[b],strict=True))
        change = result["paired"][a+"_vs_"+b] = {k:compare(pairs,k) for k in metrics}
        change["identical"] = sum(all(x[k]==y[k] for k in ("csv_sha256","servo_sha256")) for x,y in pairs)
    return result


def summarize(rows):
    stats = {"all":paired(rows)}
    for split in ("regression","holdout"):
        subset = [r for r in rows if r["split"]==split]
        for scene in ("gap","flat","stairs","nongap"):
            group = [r for r in subset if r["scene"]==scene or (scene=="nongap" and r["scene"]!="gap")]
            stats[scene+"_"+split] = paired(group)
        for profile in sorted({r["profile"] for r in subset}):
            stats[f"gap_{split}_{profile}"] = paired([r for r in subset if r["scene"]=="gap" and
                                                       r["profile"]==profile])
    return stats


def decide(stats,replay,stress):
    """Same overall pass, fall and clean constraints as Stride, applied separately to each arm."""
    evidence = replay["overall"]
    checks = dict(action_match=max(evidence[k] for k in ("max_actor_error","max_target_error_rad",
                  "max_onnx_error","max_base_error"))<=1e-4,
                  inactive=evidence["nongap_active_frames"]==0,
                  bounded=evidence["max_delta_rad"]<=.140001)
    results = {}
    for candidate in ("lift","step"):
        retained,performance = {},{}
        for seed in SEEDS:
            m = stress["stats"][candidate+"_"+seed]
            retained["noise_"+seed] = (m["nongap_same_csv_as_base"]==3 and m["nongap_actions"]["frames"]>0
                                       and m["nongap_actions"]["active_frames"]==0)
        for split in ("regression","holdout"):
            other = stats["nongap_"+split]
            retained[split] = other["paired"][candidate+"_vs_base"]["identical"]==other["n"]
            for ref in (("base","lift") if candidate=="step" else ("base",)):
                pair = candidate+"_vs_"+ref
                change = stats["gap_"+split]["paired"][pair]
                performance[pair+"_"+split] = dict(passes_not_lower=change["passed"]["net"]>=0,
                    falls_not_higher=change["fall"]["net"]<=0,
                    clean_passes=change["clean_pass"]["net"]>=int(split=="holdout"))
        stable = all(checks.values()) and all(retained.values())
        results[candidate] = dict(retention=retained,performance=performance,retained=stable,
                                  improved=stable and all(all(v.values()) for v in performance.values()))
    return dict(scope="simulation_only",promote=False,checks=checks,arms=results,
                recommendation="retain_reference" if not any(g["improved"] for g in results.values())
                else "further_simulation")


def run(root,out):
    def read(path):
        return json.loads(path.read_bytes())

    raw = root/"eval"
    proof,report = read(root/"audit.json"),read(raw/"summary.json")
    check(raw/"matrix.json",MATRIX)
    check(raw/"summary.json",proof["summary_sha256"])
    rows = report["episodes"]
    require(proof["matrix_sha256"]==report["matrix_sha256"]==MATRIX and report["complete"] and
            proof["episodes"]==len(rows)==330 and proof["native_regenerated"] and
            proof["regression_matches"]==report["regression_matches"]==78 and
            proof["ticks"]==sum(r["ticks"] for r in rows) and
            set(proof["actors"])==set(report["models"])==eval_step.ACTORS, "Missing native coverage")
    cases = eval_step.matrix()
    eval_step.stride.old.audit.check_order(rows,eval_step.ACTORS,cases)
    require(eval_step.aggregate(rows,cases)==(report["stats"],report["paired"]), "Changed native totals")
    replay,stress,targets = (read(out/k) for k in ("replay.json","noise.json","targets.json"))
    require(proof["summary_sha256"]==replay["summary_sha256"]==stress["reference_summary_sha256"]==
            targets["summary_sha256"] and stress["matrix_sha256"]==replay["matrix_sha256"]==MATRIX and
            stress["replay_matches"]==48 and stress["models"]=={k:v["sha256"] for k,v in report["models"].items()}
            and replay["overall"]["episodes"]==64 and targets["all"]["n"]==replay["overall"]["reach_feet"],
            "Unmatched replays, intervention records or stress runs")
    check(out/"replay.json",targets["replay_sha256"])
    check(out/"targets.csv",targets["events_sha256"])
    check(root/"noise/summary.json",stress["summary_sha256"])
    gains = read(root/"gains.json")
    require(stress["gains"]==gains,"Different stress gains")
    check(out/"calibration.json",gains["calibration_sha256"])
    fit = read(out/"fit.json")
    check(root/"data/index.json",fit["data"]["index_sha256"])
    for seed in SEEDS:
        check(root/"train"/seed/"phase.pt",fit["models"][seed]["sha256"])
        check(root/"train"/seed/"phase.pt",gains["predictors"][seed])
    for r in rows:
        if r["scene"]=="gap":
            r["wall_ms"] = wall_ms(raw,r)
    stats = summarize(rows)
    with (out/"scores.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"summary.json",dict(scores_sha256=sha(out/"scores.csv"),audit=proof,gains=gains,stats=stats))
    decision = decide(stats,replay,stress)
    sources = ("scores.csv","summary.json","fit.json","calibration.json","noise.json","replay.json","targets.json")
    decision.update(summary_sha256=proof["summary_sha256"],audit_sha256=sha(root/"audit.json"),
                    sha256={key:sha(out/key) for key in sources})
    write_json(out/"decision.json",decision)
    return decision


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    p.add_argument("--require-gain",action="store_true",help="Exit 2 unless the target arm improves.")
    args = p.parse_args()
    result = run(args.root,args.review)
    print(result["recommendation"])
    if args.require_gain and not result["arms"]["step"]["improved"]:
        raise SystemExit(2)
