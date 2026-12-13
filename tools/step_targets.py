"""Audit actual lip placement and ankle forecasts *when* reach acts. Read-only, no tuning."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from step_policy import PITCH, bounds
from tools.check_step import EPS, MATRIX, phase_labels
from tools.foothold_phase import SIDES, read_csv, validate
from tools.step_data import check, sha
from tools.train_step import write_json


def filter_edges(edges, visible, vx):
    """Offline control experiment. Average up to 5 consecutive visible estimates, command-compensated."""
    output = np.array(edges, dtype=float)
    for i in np.flatnonzero(visible):
        samples = [edges[i]]
        distance = 0.
        for j in range(i-1,max(i-5,-1),-1):
            distance += .02*vx[j]
            if not visible[j] or abs(edges[j]-distance-edges[i])>1.5*PITCH:
                break
            samples.append(edges[j]-distance)
        output[i] = np.mean(samples)
    return output


def edge_metrics(world_x, estimated, filtered, target, forward, gaps):
    """All x coordinates use the predictor's convention, relative to the current pelvis along world X."""
    sign = 1 if forward else -1
    edge = world_x+estimated
    actual = gaps[:,int(forward)]
    k = int(np.argmin(abs(actual-edge)))
    margin = sign*(target-estimated)
    if not np.isclose(margin,.060 if forward else .070,atol=1e-5):
        raise ValueError("Inconsistent target projection")
    err = edge-actual[k]
    smoothed = world_x+filtered-actual[k]
    return dict(opening=k+1,bank="far" if forward else "near",edge_error_mm=float(err*1000),
                filtered_error_mm=float(smoothed*1000),target_margin_mm=float((margin+sign*err)*1000),
                filtered_margin_mm=float((margin+sign*smoothed)*1000))


def events(root,r,case,openings):
    folder = root/"eval"
    key = r["case"]
    pred = root/"predictions"/r["actor"]/(key+".npz")
    log = folder/r["actor"]/(key+".csv")
    check(pred,r["predictions_sha256"])
    check(log,r["csv_sha256"])
    d,gaps = validate(read_csv(log),openings)
    with np.load(pred,allow_pickle=False) as data:
        scan,phase,target,reach = [data[k] for k in ("scan","phase","target_x","reach_rad")]
    n = len(scan)
    if n!=r["frames"] or (len(d)+9)//10!=n or not np.isfinite(target).all():
        raise ValueError("Invalid holdout decision clock")
    gate,near,far = (x.flatten().numpy() for x in bounds(torch.from_numpy(scan)))
    # Use only command values known at the policy decision. Ground truth never enters this filter.
    velocity = d["cmd_vx"][::10]
    near_s = filter_edges(near,gate & (near>-.30),velocity)
    far_s = filter_edges(far,gate,velocity)
    labels = phase_labels(d,phase)
    fired = abs(reach)>EPS
    if fired[0].any() or fired[~gate].any() or fired.sum()!=r["reach_feet"]:
        raise ValueError("Unmatched reach activation")
    rows = []
    for i,j in zip(*np.where(fired),strict=True):
        i,j = int(i),int(j)
        now = 10*i-1
        forward = reach[i,j]>0
        edge = far if forward else near
        smooth = far_s if forward else near_s
        metrics = edge_metrics(d["x"][now],edge[i],smooth[i],target[i,j],forward,gaps)
        valid = i<len(labels["valid"]) and bool(labels["valid"][i])
        xf_error = 1000*(phase[i,j,2]-labels["xf"][i,j]) if valid else None
        side = SIDES[j]
        start = not fired[i-1,j] or np.sign(reach[i-1,j])!=np.sign(reach[i,j])
        rows.append(dict(actor=r["actor"],case=key,course=case["course"],profile=r["profile"],
                         tick=10*i,foot=side,start=bool(start),correction_rad=float(reach[i,j]),
                         loaded=bool(d[side+"_support_fz"][now]>=20),valid=valid,xf_error_mm=xf_error,**metrics))
    return rows


def summarize(rows):
    def mae(key):
        vals = [abs(r[key]) for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    def margins(key):
        return dict(outside_bank=sum(r[key]<0 for r in rows),under_30mm=sum(r[key]<30 for r in rows))

    return dict(n=len(rows),episodes=len({(r["actor"],r["case"]) for r in rows}),
                loaded=sum(r["loaded"] for r in rows),valid=sum(r["valid"] for r in rows),
                edge_mae_mm=mae("edge_error_mm"),filtered_mae_mm=mae("filtered_error_mm"),
                xf_mae_mm=mae("xf_error_mm"),target=margins("target_margin_mm"),
                filtered=margins("filtered_margin_mm"))


def run(root,out):
    audit = json.loads((out/"replay.json").read_bytes())
    check(root/"eval/summary.json",audit["summary_sha256"])
    check(root/"eval/matrix.json",MATRIX)
    doc = json.loads((root/"eval/matrix.json").read_bytes())
    cases = {c["case"]:c for c in doc["protocol"]["cases"] if c["scene"]=="gap" and c["split"]=="holdout"}
    chosen = [r for r in audit["episodes"] if r["actor"].startswith("step_") and r["scene"]=="gap"]
    expected = {(a,c) for a in ("step_s1","step_s2") for c in cases}
    if len(chosen)!=len(expected) or {(r["actor"],r["case"]) for r in chosen}!=expected:
        raise ValueError("Expected all Step gap holdouts")
    rows = []
    for r in chosen:
        case = cases[r["case"]]
        rows.extend(events(root,r,case,doc["scenes"][case["course"]]["gaps_m"]))
    if not rows:
        raise ValueError("No targets to audit")
    with (out/"targets.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(replay_sha256=sha(out/"replay.json"),events_sha256=sha(out/"targets.csv"),
                  summary_sha256=audit["summary_sha256"],
                  protocol=dict(eligibility="Every step reach above 1e-6 rad, before integration",
                                start="First foot decision after inactivity or reversal of reach",
                                margin="Positive into chosen bank, world x, requested target only",
                                forecast="Ankle x error on valid 100 ms windows, after feedback",
                                filtered="Diagnostic only. Retain bank decision, use up to 5 past/current scans and command speed"),
                  all=summarize(rows),starts=summarize([r for r in rows if r["start"]]),
                  valid=summarize([r for r in rows if r["valid"]]),
                  groups={key:{v:summarize([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
                          for key in ("actor","bank","profile","course")})
    write_json(out/"targets.json",report)
    print(report["all"],report["starts"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    args = p.parse_args()
    run(args.root,args.review)
