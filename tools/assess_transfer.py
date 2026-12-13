"""Final cross-waveform test: only C chirps and sine sweeps withheld from both fits."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools import anchor_history as ah, servo_network as net, servo_rich as rich, servo_transfer
from tools.assess_servos import predict as v1_predict
from tools.fetch_anchor_g1 import verify
from tools.fit_anchor_g1 import JOINTS, read
from tools.identify_servos import load
from tools.stairs import sha

ARMS = ("fir","physics","actuator_v1","residual_v1","actuator_v2","residual_v2")


def hold(t,u):
    """20 ms post-hoc ZOH. At each grid event only a command at or before it is known."""
    query = t//20_000_000 * 20_000_000
    return u[np.searchsorted(t,query,side="right")-1]


def outputs(t,u,prefix,v1,v2):
    base = v1_predict(t,u,prefix,v1)
    result = dict(fir=base["fir"],physics=base["physics"])
    for key in rich.ARMS:
        result[key+"_v1"] = base[key]
        result[key+"_v2"] = rich.predict(t,u,prefix,v2,key)
    return result


def errors(t,u,q,v1,v2):
    prefix = q[t < net.SECOND]
    ys = outputs(t,u,prefix,v1,v2)
    grouped = {}
    for k, vals in ys.items():
        idx = t>=net.SECOND
        grouped[k] = vals[idx].mean(axis=1)-q[idx]
        if vals.shape[1]>1:
            grouped.update({k+"_"+str(seed): vals[idx,i]-q[idx] for i,seed in enumerate(net.SEEDS)})
    return grouped


def aggregate(rows):
    if not rows or any(set(rows[0])!=set(r) for r in rows):
        raise ValueError("Unpaired test")
    for row in rows:
        n = len(row["physics"])
        if not n or any(v.shape!=(n,) or not np.isfinite(v).all() for v in row.values()):
            raise ValueError("Invalid prediction errors")
    scores = {}
    for k in rows[0]:
        joined = np.concatenate([r[k] for r in rows])
        scores[k] = dict(rmse=ah.rmse(joined))
        if k in ARMS:
            scores[k].update(p95=float(np.percentile(np.abs(joined),95)),
                             macro_rmse=float(np.mean([ah.rmse(r[k]) for r in rows])),
                             wins={b:sum(ah.rmse(r[k])<ah.rmse(r[b]) for r in rows) for b in ARMS if k!=b})
    return dict(samples=sum(len(r["physics"]) for r in rows),trials=len(rows),scores=scores)


def run(root,data,dest):
    import pyarrow as pa
    pa.set_cpu_count(1)
    v1, first = load(root/"models")
    v2, second = rich.read_models(root/"rich",root/"models")
    original_test = json.loads((root/"test/trials.json").read_bytes())
    prior = first["trials"]+second["trials"]+original_test
    seen = {m["experiment"] for m in prior}
    digests = {m["sha256"] for m in prior}
    if len(seen)!=87 or len(digests)!=87:
        raise ValueError("Unexpected overlap across prior records")
    all_rows, held, log, scores = [],[],[],[]
    for joint,wave,pose,_,item in servo_transfer.records():
        if pose!="c":
            continue
        path = data/Path(item["path"]).name
        verify(path,item)
        meta,t,x = read(path)
        if meta["experiment"] in seen or item["sha256"] in digests:
            raise ValueError("Cannot score a previously used experiment")
        digests.add(item["sha256"])
        seen.add(meta["experiment"])
        j = JOINTS.index(joint)
        u, q = x[:,j,0],x[:,j,1]
        raw = errors(t,u,q,v1[joint],v2[joint])
        posthoc = errors(t,hold(t,u),q,v1[joint],v2[joint])
        all_rows.append(raw)
        held.append(posthoc)
        log.append(dict(joint=joint, wave=wave, experiment=meta["experiment"],sha256=item["sha256"]))
        scores.append(dict(joint=joint,wave=wave,file=path.name,samples=len(raw["physics"]),
                           **{k:ah.rmse(raw[k]) for k in ARMS},
                           **{"hold_"+k:ah.rmse(posthoc[k]) for k in ARMS}))
        print(joint,wave,*(f"{ah.rmse(raw[k]):.6f}" for k in ARMS),flush=True)
    if len(seen)!=99 or len(log)!=12:
        raise ValueError("Missing test trial")
    groups = {wave:aggregate([r for r,m in zip(all_rows,log) if m["wave"]==wave])
              for wave in ("sine-sweep","chirp")}
    result = dict(code=ah.digest(Path(__file__)), scoring=ah.digest(Path(__file__).with_name("assess_servos.py")),
                  model_sha256={f:sha(root/f/"manifest.json") for f in ("models","rich")},trials=log,
                  arms=list(ARMS), all=aggregate(all_rows), by_wave=groups,posthoc_hold_20ms=aggregate(held),
                  distinct_experiments=len(seen),units="source actual_q units; calibration from [0.2,1) s")
    for key in ("all","posthoc_hold_20ms"):
        print(key, result[key]["samples"], {k:round(result[key]["scores"][k]["rmse"],7) for k in ARMS})
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"scores.csv").open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(scores[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    result["scores_sha256"] = sha(dest/"scores.csv")
    ah.save(dest/"summary.json",result)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/g1_sysid"))
    parser.add_argument("--data",type=Path,default=Path("runs/g1_external/servo_transfer"))
    parser.add_argument("--dest",type=Path,default=Path("review/g1-servo-transfer"))
    args = parser.parse_args()
    run(args.root,args.data,args.dest)
