"""Run non-intervening bench models beside recorded SIL motion and flag extrapolation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import anchor_history as ah, servo_network as nn, servo_rich as rich
from tools.assess_transfer import outputs
from tools.fit_anchor_g1 import JOINTS, read
from tools.identify_servos import load
from tools.stairs import sha

BRANCHES = ("physics","actuator_v2","residual_v2")


def envelope(t,u):
    """Target, 20 ms change, excursion. Caller indexes full records before masking."""
    return np.column_stack((u,-rich.increments(t,u,[20]),u-u[0]))


def bounds(data,manifest):
    # Training only, not development pose B, transfer pose C, or simulator stats.
    pools = {j:[] for j in JOINTS}
    for row in manifest["trials"]:
        if row["pose"]!="a":
            continue
        ms = row["wave"]=="multisine"
        path = data/("single" if ms else "servo_transfer")/row["file"]
        if sha(path)!=row["sha256"]:
            raise ValueError("Changed excitation data")
        _,t,x = read(path)
        j = JOINTS.index(row["joint"])
        use = ah.window(t,"fit") if ms else t>=nn.SECOND
        features = envelope(t,x[:,j,0])[use]
        pools[row["joint"]].append(np.stack((features.min(0),features.max(0))))
    if not all(len(rows)==4 for rows in pools.values()):
        raise ValueError("Missing identification input")
    return {j:np.stack(rows) for j,rows in pools.items()}


def outside(e,boxes):
    hits = ((e[None,:,:]>=boxes[:,0,None,:]) & (e[None,:,:]<=boxes[:,1,None,:]))
    return ~hits.all(axis=2).any(axis=0)


def one(t,u,q,old,new,limits):
    use = t>=nn.SECOND
    if not use.any():
        raise ValueError("Too short for matched shadow calibration")
    pred = outputs(t,u,q[~use],old,new)
    signals = {k:pred[k][use].mean(1) for k in BRANCHES}
    out = {"outside":outside(envelope(t,u)[use],limits)}
    for k in rich.ARMS:
        x,_ = rich.inputs(t,u,new["physics"],k)
        out[k+"_clipped"] = (np.abs(x[use]/np.array(new[k]["x_scale"]))>5.).any(axis=1)
    out.update({k+"_vs_sim":a-q[use] for k,a in signals.items()})
    out["network_disagreement"] = signals["actuator_v2"]-signals["residual_v2"]
    return out


def summarize(rows):
    flags = ("outside","actuator_clipped","residual_clipped")
    merged = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return dict(points=len(merged["outside"]), counts={f:int(merged[f].sum()) for f in flags},
                fractions={f:float(merged[f].mean()) for f in flags},
                rmse={k:ah.rmse(v) for k,v in merged.items() if k not in flags})


def run(root,data,output):
    base = root/"shadow_inputs"
    old,_ = load(root/"models")
    new,manifest = rich.read_models(root/"rich",root/"models")
    limits = bounds(data,manifest)
    info = json.loads((base/"index.json").read_bytes())
    ref = json.loads(Path("runs/g1_alignment/eval/summary.json").read_bytes())
    remaining = {(r["actor"],r["case"]):r for r in ref["episodes"]
                 if r["profile"]=="fixed" and r["actor"] in ("control_s1","timed_s2")}
    if info["joints"]!=list(JOINTS) or len(remaining)!=20:
        raise ValueError("Wrong joint order or task matrix")
    groups = {}
    for r in info["episodes"]:
        path = base/r["file"]
        source = remaining.pop((r["actor"],r["case"]))
        if (sha(path)!=r["sha256"] or r["csv_sha256"]!=source["csv_sha256"] or
                source["scene"]!=r["scene"]):
            raise ValueError("Changed shadow trace")
        with np.load(path,allow_pickle=False) as raw:
            t,u,q = raw["t"],raw["u"],raw["q"]
        if (not np.array_equal(t,np.arange(r["samples"])*2_000_000) or
                u.shape!=q.shape or u.shape!=(len(t),len(JOINTS)) or not np.isfinite(q).all()):
            raise ValueError("Bad trace alignment")
        for j,name in enumerate(JOINTS):
            record = one(t,u[:,j],q[:,j],old[name],new[name],limits[name])
            for k in ("all",r["scene"],r["actor"],name):
                groups.setdefault(k,[]).append(record)
    if remaining:
        raise ValueError("Incomplete matrix")
    result = dict(index_sha256=sha(base/"index.json"), source_sha256=ah.digest(Path(__file__)),
                  models_sha256=sha(root/"rich/manifest.json"),cases=len(info["episodes"]),
                  box_columns=["command_q","delta20","excursion_from_initial"],
                  statistics={k:summarize(rows) for k,rows in groups.items()},
                  note="Disagreement with simulation after 1 s simulated offset calibration. No hardware error label.")
    print(result["statistics"]["all"])
    ah.save(output,result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/g1_sysid"))
    parser.add_argument("--data",type=Path,default=Path("runs/g1_external"))
    parser.add_argument("--output",type=Path,default=Path("review/g1-servo-shadow.json"))
    args = parser.parse_args()
    run(args.root,args.data,args.output)
