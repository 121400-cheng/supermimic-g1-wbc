"""Measure paired trajectories from the first policy correction on each new double gap."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.check_step import MATRIX
from tools.foothold_phase import SIDES, read_csv
from tools.step_data import check, sha
from tools.train_step import write_json

DELAYS = (20,60,100,160)


def differences(reference,trial,correction):
    """Align at the first nonzero change. Allow no previous difference in recorded physical state."""
    if len(correction)!=(len(trial)+9)//10 or correction.shape[1:]!=(2,) or not np.isfinite(correction).all():
        raise ValueError("Missing decision samples")
    times = np.flatnonzero((correction!=0).any(1))
    if not len(times):
        if not np.array_equal(trial,reference):
            raise ValueError("Trajectories differ without correction")
        return dict(fired=False)
    first = int(times[0])
    tick = 10*first
    if not tick or not np.array_equal(trial[:tick],reference[:tick]):
        raise ValueError("Unmatched pre-intervention history")
    foot = int(abs(correction[first]).argmax())
    side = SIDES[foot]
    action = correction[first,foot]
    row = dict(fired=True,first_ms=2*tick,side=side,first_rad=float(action),
               simultaneous=bool(correction[first,1-foot]!=0),
               already_hit=bool((trial["left_wall"][:tick]+trial["right_wall"][:tick]).any()))
    for ms in DELAYS:
        end = tick+ms//2
        if end>min(len(trial),len(reference)):
            break
        for field,key in (("_ankle_x","x"),("_sole_z","z")):
            name = side+field
            row[f"{key}_{ms}"] = float((trial[name][end-1]-reference[name][end-1])*1000)
        row[f"directed_x_{ms}"] = row[f"x_{ms}"]*float(np.sign(action))
        row[f"contact_{ms}"] = bool((trial["left_wall"][tick:end]+trial["right_wall"][tick:end]).any())
        row[f"reference_contact_{ms}"] = bool(
            (reference["left_wall"][tick:end]+reference["right_wall"][tick:end]).any())
    return row


def aggregate(rows,metric):
    fired = [r for r in rows if r["fired"]]
    valid = [r for r in fired if not r["already_hit"] and not r["simultaneous"]]
    data = {}
    for ms in DELAYS:
        keep = [r for r in valid if f"x_{ms}" in r]
        def stats(field):
            vals = [r[f"{field}_{ms}"] for r in keep]
            return dict(median_mm=float(np.median(vals)) if vals else None,positive=sum(v>0 for v in vals))
        data[str(ms)] = dict(n=len(keep),effect=stats(metric),x=stats("x"),z=stats("z"),
                              contact=sum(r[f"contact_{ms}"] for r in keep),
                              reference_contact=sum(r[f"reference_contact_{ms}"] for r in keep))
    return dict(pairs=len(rows),fired=len(fired),eligible=len(valid),delays=data)


def run(root,out):
    audit = json.loads((out/"replay.json").read_bytes())
    check(root/"eval/matrix.json",MATRIX)
    path = root/"eval/summary.json"
    check(path,audit["summary_sha256"])
    lookup = {(r["actor"],r["case"]):r for r in json.loads(path.read_bytes())["episodes"]
              if r["scene"]=="gap" and r["split"]=="holdout"}
    rows = []
    for r in audit["episodes"]:
        if r["scene"]!="gap":
            continue
        name,key = r["actor"],r["case"]
        lift = name.startswith("lift_")
        ref = ("base_" if lift else "lift_")+name[-2:]
        pred = root/"predictions"/name/(key+".npz")
        check(pred,r["predictions_sha256"])
        with np.load(pred,allow_pickle=False) as a:
            correction = a["lift_rad" if lift else "reach_rad"]
        logs = []
        for actor in (ref,name):
            row = lookup[actor,key]
            path = root/"eval"/row["csv"]
            check(path,row["csv_sha256"])
            logs.append(read_csv(path))
        rows.append(dict(actor=name,reference=ref,case=key,arm="lift" if lift else "step",
                         **differences(*logs,correction)))
    if len(rows)!=40 or len({(r["actor"],r["case"]) for r in rows})!=40:
        raise ValueError("Incomplete pairs")
    with (out/"response.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(summary_sha256=audit["summary_sha256"],replay_sha256=sha(out/"replay.json"),
                  csv_sha256=sha(out/"response.csv"),
                  method="First nonzero correction, identical prehistory, exclude both feet or previous wall. "
                         "Measure the complete subsequent closed loop, including any later corrections.",
                  lift=aggregate([r for r in rows if r["arm"]=="lift"],"z"),
                  step=aggregate([r for r in rows if r["arm"]=="step"],"directed_x"))
    write_json(out/"response.json",report)
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    args = p.parse_args()
    run(args.root,args.review)
