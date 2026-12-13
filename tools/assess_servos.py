"""Evaluate frozen Anchor-Lab right-leg predictors on untouched poses and waveforms.

Requires only numpy, pyarrow and optionally numba. No training framework, control
SDK or motor connection is used. Post-prefix responses use only causal commands.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from tools import anchor_history as history, servo_holdout, servo_network as net
from tools.fetch_anchor_g1 import recordings, verify
from tools.fit_anchor_g1 import JOINTS, causal_indices, read
from tools.identify_servos import ARMS, load, raw_physics, single_paths
from tools.stairs import sha

FAMILIES = ("multisine", *servo_holdout.WAVES, "multi")
NN = ("actuator", "residual")


def predict(t, u, prefix_q, params):
    """Shape N x 1 for each analytic arm, N x number_of_seeds for learned arms."""
    x = net.features(t,u)
    servo = params["physics"]
    physical = raw_physics(t,u,servo)
    outputs = {"command":u, "linear":raw_physics(t,u,servo["linear"]),
               "physics":physical, "fir": u + x @ np.array(params["fir"]["taps"][1:])}
    result = {k:net.calibrate(t, y, prefix_q)[:,None] for k,y in outputs.items()}
    for arm,base in (("actuator",u),("residual",physical)):
        result[arm] = net.infer_features(t,x,prefix_q,params[arm],base)
    return result


def legacy(t, u, prefix, taps):
    """Previous FIR, for comparison on single-joint runs only. It used a multi-joint prior."""
    idx = causal_indices(t)
    y = u.copy()
    y[-len(idx):] = u[idx] @ np.array(taps)
    return net.calibrate(t, y, prefix)


def datasets(root):
    paths = single_paths(root/"single")
    for j,name in enumerate(JOINTS):
        path, item = paths[name,"c"]
        yield "multisine", path, item, [j]
    for joint, family, _, item in servo_holdout.records():
        yield family, root/"servo_holdout"/Path(item["path"]).name, item, [JOINTS.index(joint)]
    for _, item in recordings():
        yield "multi", root/"anchor"/Path(item["path"]).name, item, range(len(JOINTS))


def errors(t, u, q, mask, params, taps=None):
    prefix = q[t<net.SECOND].copy()
    if not mask.any() or t[mask].min() < net.SECOND:
        raise ValueError("Scoring inside the calibration prefix")
    pred = predict(t,u,prefix,params)
    score = {name: pred[name][mask].mean(1) - q[mask] for name in ARMS}
    for arm in NN:
        for k,seed in enumerate(net.SEEDS):
            score[f"{arm}_{seed}"] = pred[arm][mask,k] - q[mask]
    if taps is not None:
        score["legacy_fir"] = legacy(t,u,prefix,taps)[mask] - q[mask]
    return score


def metrics(rows, details=False):
    """Compute sample-weighted RMSE, plus equal-joint-trial RMSE means and paired counts."""
    if not rows or any(r.keys()!=rows[0].keys() for r in rows):
        raise ValueError("Unpaired outputs")
    n = sum(len(r["physics"]) for r in rows)
    if any(v.shape != r["physics"].shape or v.ndim!=1 or not len(v) or not np.isfinite(v).all()
           for r in rows for v in r.values()):
        raise ValueError("Non-finite, empty or misaligned errors")
    rmse, p95, mean, wins = {}, {}, {}, {}
    for k in rows[0]:
        e = np.concatenate([r[k] for r in rows])
        rmse[k] = history.rmse(e)
        if details and (k in ARMS or k=="legacy_fir"):
            p95[k] = float(np.quantile(abs(e),.95))
            mean[k] = float(np.mean([history.rmse(r[k]) for r in rows]))
            wins[k] = {base:sum(history.rmse(r[k]) < history.rmse(r[base]) for r in rows)
                       for base in ("fir","physics","actuator") if base != k}
    result = dict(samples=n,joint_trials=len(rows),rmse=rmse)
    if details:
        result.update(p95_abs=p95,macro_rmse=mean,paired_wins=wins,
                      residual_change_pct_vs_physics=100*(rmse["residual"]/rmse["physics"]-1)
                      if rmse["physics"] else None)
    return result


def evaluate(data, models, dest, prior):
    import pyarrow as pa
    pa.set_cpu_count(1)
    fitted, manifest = load(models)
    model_sha = sha(models/"manifest.json")
    seen = {m["experiment"] for m in manifest["trials"]}
    if len(seen)!=12:
        raise ValueError("Missing or duplicate fitting experiment")
    old = json.loads((prior/"coefficients.json").read_bytes())
    ref = json.loads(Path("review/g1-anchor-history.json").read_bytes())
    if history.digest(prior/"coefficients.json")!=ref["coefficients_sha256"]:
        raise ValueError("Wrong previous coefficients")
    dest.mkdir(exist_ok=False, parents=True)
    raw, scores, log = defaultdict(list), [], []
    expected = dict(multisine=6, step=6, **{"slow-ramp":6, "varying-amp":6, "multi":90})
    for family,path,item,joints in datasets(data):
        verify(path, item)
        meta, t, values = read(path)
        meta.pop("split")
        if meta["experiment"] in seen:
            raise ValueError("Fitting and test experiments overlap")
        seen.add(meta["experiment"])
        log.append(dict(**meta, sha256=item["sha256"], family=family))
        if family=="multisine" and t[-1]<126_000_000_000:
            raise ValueError("Incomplete C trial")
        used = history.window(t,"test") if family=="multisine" else t>=net.SECOND
        for j in joints:
            name = JOINTS[j]
            u,q = values[:,j,0], values[:,j,1]
            e = errors(t,u,q,used,fitted[name],None if family=="multi" else old["joints"][name]["taps"])
            result = metrics([e])
            raw[family].append((name,e))
            scores.append(dict(family=family, file=path.name, joint=name, samples=result["samples"],
                               **result["rmse"]))
    summary = dict(manifest_sha256=model_sha, evaluated_by=history.digest(Path(__file__)),
                   legacy_coefficients_sha256=ref["coefficients_sha256"],
                   records=len(log), groups={}, by_joint={}, units="source actual_q units")
    if len(log)!=39 or {k:len(v) for k,v in raw.items()}!=expected:
        raise ValueError("Incomplete held-out trial set")
    for family in FAMILIES:
        pairs = raw[family]
        overall = metrics([e for _,e in pairs], True)
        summary["groups"][family] = overall
        summary["by_joint"][family] = {n:metrics([e for j,e in pairs if j==n]) for n in JOINTS}
        print(family,overall["samples"],{k:round(v,7) for k,v in overall["rmse"].items()
              if k in ARMS or k=="legacy_fir"}, "hybrid wins", overall["paired_wins"]["residual"],flush=True)
    primary = summary["groups"]["multisine"]
    if (primary["samples"]!=ref["test"]["samples"] or
            abs(primary["rmse"]["legacy_fir"]-ref["test"]["rmse"]["history"])>1e-11):
        raise ValueError("Did not reproduce historical test")
    if sha(models/"manifest.json")!=model_sha:
        raise ValueError("Model manifest changed")
    load(models)
    with (dest/"joint_scores.csv").open("x",encoding="utf-8",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(scores[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    history.save(dest/"trials.json",log)
    summary.update(samples=sum(g["samples"] for g in summary["groups"].values()),
                   scores_sha256=sha(dest/"joint_scores.csv"), trials_sha256=sha(dest/"trials.json"))
    history.save(dest/"summary.json",summary)
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("runs/g1_external"))
    parser.add_argument("--models",type=Path,default=Path("runs/g1_sysid/models"))
    parser.add_argument("--dest",type=Path,default=Path("runs/g1_sysid/test"))
    parser.add_argument("--prior",type=Path,default=Path("runs/g1_ascent/anchor/final"))
    args = parser.parse_args()
    evaluate(args.data,args.models,args.dest,args.prior)
