"""Pair by course, profile and source seed. Keep new routes separate from the development set."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from tools.archive_stride import MATRIX
from tools.eval_stride import ACTORS, ROLES, check, matrix, require, sha

PAIRS = (("route","default"),("route","specialist"),("plan","route"),("plan","default"),("plan","specialist"))
SEEDS = ("s1","s2")
FIELDS = ("actor","split","scene","course","profile","case","passed","fall","stop","drop","wall","pit",
          "clean_pass","wall_ms","ticks","end_x_m","max_lateral_m","csv_sha256","servo_sha256")


def compare(pairs, key):
    delta, courses, by_seed = [], {}, dict.fromkeys(SEEDS,0)
    for new,ref in pairs:
        seed = ref["actor"].split("_")[-1]
        d = int(new[key])-int(ref[key])
        delta.append(d)
        by_seed[seed] += d
        courses[ref["course"]] = courses.get(ref["course"],0)+d
    return dict(gained=delta.count(1), lost=delta.count(-1), net=sum(delta), by_seed=by_seed,
                by_course=courses, omit_one_course_net=[sum(delta)-max(courses.values()),
                sum(delta)-min(courses.values())] if len(courses)>1 else None)


def summarize(rows, *, include_monitor=False):
    roles = (*ROLES, "monitor") if include_monitor else ROLES
    comparisons = (*PAIRS, ("plan","monitor"), ("monitor","route"), ("monitor","default")) if include_monitor else PAIRS
    cases = {r["case"] for r in rows}
    index = {(r["actor"],r["case"]):r for r in rows}
    require(len(index)==len(rows) and set(index)=={(f"{a}_{s}",k) for a in roles for s in SEEDS for k in cases},
            "Missing or duplicated trial")
    stats = {}
    for split in ("regression","holdout"):
        for scene in ("main","gap","stairs","flat","nongap"):
            ids = sorted({r["case"] for r in rows if r["split"]==split and
                          (scene=="main" or r["scene"]==scene or (scene=="nongap" and r["scene"]!="gap"))})
            if not ids:
                continue
            by_role = {a:[index[f"{a}_{s}",k] for s in SEEDS for k in ids] for a in roles}
            group = stats[f"{scene}_{split}"] = dict(n=len(ids)*2,groups={},paired={})
            metrics = ["passed","fall","stop","drop"]
            if scene=="gap":
                metrics.extend(["wall","pit","clean_pass"])
            for name,group_rows in by_role.items():
                summary = group["groups"][name] = {k:sum(r[k] for r in group_rows) for k in metrics}
                if scene=="gap":
                    successful = [r["wall_ms"] for r in group_rows if r["passed"]]
                    summary["median_wall_ms_on_pass"] = median(successful) if successful else None
            for candidate,ref in comparisons:
                pairs = list(zip(by_role[candidate],by_role[ref],strict=True))
                matched = group["paired"][f"{candidate}_vs_{ref}"] = {k:compare(pairs,k) for k in metrics}
                matched["identical"] = sum(all(a[k]==b[k] for k in ("csv_sha256","servo_sha256")) for a,b in pairs)
    return stats


def wall_ms(root,row):
    path = root/row["csv"]
    check(path,row["csv_sha256"])
    with path.open() as f:
        names = next(f).strip().split(",")
        side = np.loadtxt(f,delimiter=",",usecols=[names.index(k) for k in ("left_wall","right_wall")],ndmin=2)
    require(len(side)==row["ticks"] and np.isin(side,[0,1]).all() and bool(side.any())==row["wall"],
            "Inconsistent contact timeline")
    return 2*int(side.any(axis=1).sum())


def run(root,out,*,monitor_audit=None):
    raw = root/"eval"
    proof = json.loads((out/"audit.json").read_bytes())
    check(raw/"summary.json",proof["summary_sha256"])
    check(raw/"matrix.json",MATRIX)
    data = json.loads((raw/"summary.json").read_bytes())
    rows = data["episodes"]
    cases = {c["case"]:c for c in matrix()}
    require(proof["native_regenerated"] and proof["matrix_sha256"]==data["matrix_sha256"]==MATRIX and
            len(rows)==proof["episodes"]==424 and proof["regression_matches"]==156 and
            set(proof["actors"])==set(data["models"])==ACTORS and
            sum(r["ticks"] for r in rows)==proof["ticks"] and
            all(all(r[k]==v for k,v in cases[r["case"]].items()) for r in rows), "Incomplete review")
    for row in rows:
        if row["scene"]=="gap":
            row["wall_ms"] = wall_ms(raw,row)
    details = {}
    if monitor_audit:
        folder = root/"ablation"
        proof_extra = json.loads(monitor_audit.read_bytes())
        check(folder/"eval/summary.json",proof_extra["summary_sha256"])
        check(folder/"eval/matrix.json",MATRIX)
        extra = json.loads((folder/"eval/summary.json").read_bytes())
        require(proof_extra["native_regenerated"] and proof_extra["matrix_sha256"]==extra["matrix_sha256"]==MATRIX
                and set(proof_extra["actors"])==set(extra["models"])=={"plan_s1","plan_s2"}
                and len(extra["episodes"])==proof_extra["episodes"]==106
                and sum(r["ticks"] for r in extra["episodes"])==proof_extra["ticks"]
                and all(all(r[k]==v for k,v in cases[r["case"]].items()) for r in extra["episodes"]),
                "Incomplete ablation")
        for tag,info in extra["models"].items():
            path = Path("train")/tag/"training_scan.json"
            monitor = json.loads((folder/path).read_bytes())
            require(monitor.pop("stride_monitor_only",False) is True and
                    monitor==json.loads((root/path).read_bytes()),"Different training budgets or initial policies")
            data["models"][tag.replace("plan_","monitor_")] = info
        for row in extra["episodes"]:
            if row["scene"]=="gap":
                row["wall_ms"] = wall_ms(folder/"eval",row)
            rows.append(dict(row,actor=row["actor"].replace("plan_","monitor_")))
        details["monitor_audit"] = proof_extra
    stats = summarize(rows,include_monitor=bool(monitor_audit))
    scores = out/"scores.csv"
    with scores.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n")
        writer.writeheader()
        for r in sorted(rows,key=lambda r:(r["split"],r["case"],r["actor"])):
            writer.writerow({k:r.get(k) if r["scene"]=="gap" or k not in ("wall","pit","clean_pass") else None
                             for k in FIELDS})
    files = ("loco4d_policy.py","perceptive_wbc.py","stride_training.py","tools/train_stride.sh",
             "tools/export_aligned.py","tools/export_stride.py","tools/check_stride.py","tools/report_stride.py")
    manifest = dict(schema=1,audit=proof,scores_sha256=sha(scores),stats=stats,**details,
                    source_sha256={k:sha(Path(k)) for k in files},models={})
    for name,info in data["models"].items():
        model = manifest["models"][name] = dict(onnx_sha256=info["sha256"])
        if name.startswith(("plan_","monitor_")):
            run_root = root/"ablation" if name.startswith("monitor_") else root
            folder = run_root/"train"/name.replace("monitor_","plan_")
            model["training"] = json.loads((folder/"stride.json").read_bytes())
            model["config_sha256"] = sha(folder/"training_scan.json")
    (out/"summary.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for k in ("gap_regression","gap_holdout","nongap_regression","nongap_holdout"):
        print(k,stats[k]["groups"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_stride"))
    p.add_argument("--out",type=Path,default=Path("review/g1-stride"))
    p.add_argument("--monitor-audit",type=Path)
    args = p.parse_args()
    run(args.root,args.out,monitor_audit=args.monitor_audit)
