"""Fit causal foot forecasts from the audited previous campaign, without new courses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from step_policy import HORIZON_MS, LOAD_N, PhaseModel, features
from tools.step_data import MATRIX, SUMMARY, check, select, sha

SEEDS = {"s1": 31103, "s2": 37039}
SCENES = ("gap", "flat", "stairs")
BATCH = 768
EPOCHS = 36


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_data(root, prior):
    index = root/"data/index.json"
    meta = json.loads(index.read_bytes())
    check(prior/"eval/summary.json", SUMMARY)
    rows = select(json.loads((prior/"eval/summary.json").read_bytes())["episodes"])
    expected = {(r["actor"],r["case"]):r for r in rows}
    if not (meta["complete"] and meta["matrix_sha256"] == MATRIX and meta["summary_sha256"] == SUMMARY
            and meta["future_ms"] == HORIZON_MS and meta["policy_hz"] == 50):
        raise ValueError("Not the audited 100 ms dataset")
    groups = {split:[] for split in ("regression","holdout")}
    for row in meta["episodes"]:
        old = expected.pop((row["actor"],row["case"]),None)
        if old is None or any(row[k]!=old[k] for k in ("course","split","profile","scene","csv_sha256","servo_sha256")):
            raise ValueError("Episode membership or provenance mismatch")
        file = index.parent/row["actor"]/(row["case"]+".npz")
        check(file,row["sha256"])
        with np.load(file,allow_pickle=False) as d:
            valid = d["valid"]
            if valid.dtype != np.bool_ or valid.sum()!=row["valid"] or len(valid)!=row["frames"]:
                raise ValueError("Invalid label filter")
            obs = torch.from_numpy(d["obs"][valid])
            loads = np.stack((d["load"],d["future_load"]),axis=-1)>=LOAD_N
            targets = np.concatenate((d["foot"],d["future"],loads),axis=2)[valid]
            scene = torch.full((len(obs),), SCENES.index(row["scene"]),dtype=torch.long)
            groups[row["split"]].append((features(obs),torch.from_numpy(targets),scene))
    if expected:
        raise ValueError("Missing episodes")
    data = {k:tuple(map(torch.cat,zip(*v,strict=True))) for k,v in groups.items()}
    counts = {k:dict(episodes=len(groups[k]),frames=len(s),
                     by_scene={name:int((s==i).sum()) for i,name in enumerate(SCENES)})
              for k,(_,_,s) in data.items()}
    return data, dict(index_sha256=sha(index),counts=counts,checked=meta["frames"],
                      max_action_error=meta["max_action_error"])


def objective(model,x,y,scene):
    logits = model.logits(x)
    err = (logits[...,:4]*model.units-y[...,:4])/.04
    pos = F.smooth_l1_loss(err, torch.zeros_like(err),reduction="none")
    # No observable absolute stair elevation. Do not learn an index of the staircase.
    z = (scene!=SCENES.index("stairs"))[:,None].float()
    metric = (pos[...,0]+pos[...,2]+z*(pos[...,1]+pos[...,3]))/(2+2*z)
    return metric.mean()+F.binary_cross_entropy_with_logits(logits[...,4:],y[...,4:])


def classification(p,y):
    correct = (p>=.5)==y.bool()
    classes = [correct[y==k].float().mean().item() for k in (0,1) if (y==k).any()]
    return dict(accuracy=float(correct.float().mean()),
                balanced_accuracy=sum(classes)/2 if len(classes)==2 else None,
                brier=float((p-y).square().mean()))


@torch.no_grad()
def measure(model, data):
    x,y,scene = data
    pred = model.decode(model.logits(x))
    report = {}
    for i,name in enumerate(SCENES):
        a,b = pred[scene==i],y[scene==i]
        if not len(a):
            continue

        def mm(delta):
            return float(delta.abs().mean()*1000)

        report[name] = dict(frames=len(a),now=classification(a[...,4],b[...,4]),
                         future=classification(a[...,5],b[...,5]),
                         persist=classification(b[...,4],b[...,5]),
                         x_mm=mm(a[...,0]-b[...,0]),future_x_mm=mm(a[...,2]-b[...,2]),
                         persist_x_mm=mm(b[...,0]-b[...,2]),
                         z_mm=None if name=="stairs" else mm(a[...,1]-b[...,1]),
                         future_z_mm=None if name=="stairs" else mm(a[...,3]-b[...,3]),
                         persist_z_mm=None if name=="stairs" else mm(b[...,1]-b[...,3]))
    return report


def train(out,data,seed,index_sha256,epochs,resume=False):
    if epochs<1:
        raise ValueError("Positive epoch count required")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+1)
    x,y,scene = data["regression"]
    model = PhaseModel()
    model.center.copy_(x.mean((0,1)))
    model.spread.copy_(x.std((0,1),correction=0).clamp_min(.02))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0005)
    recipe = dict(seed=seed,index_sha256=index_sha256,batch=BATCH,horizon_ms=HORIZON_MS,
                  load_n=LOAD_N,version=1)
    path = out/"phase.pt"
    history = []
    if resume:
        state = torch.load(path, map_location="cpu",weights_only=True)
        if state["recipe"]!=recipe or state["epoch"]>epochs:
            raise ValueError("Checkpoint recipe or epoch mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["rng"])
        history = state["history"]
    else:
        out.mkdir(parents=True,exist_ok=False)
    for epoch in range(len(history)+1,epochs+1):
        lr = .002 if epoch<=20 else .0007 if epoch<=30 else .00025
        optimizer.param_groups[0]["lr"] = lr
        loss_sum = 0.
        for idx in torch.randperm(len(x),generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model,x[idx],y[idx],scene[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())*len(idx)
        with torch.no_grad():
            val = float(objective(model,*data["holdout"]))
        entry = dict(epoch=epoch,lr=lr,train=loss_sum/len(x),validation=val)
        history.append(entry)
        if epoch%6==0 or epoch==epochs:
            print(seed,entry,flush=True)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(recipe=recipe,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                            rng=generator.get_state(),history=history),tmp)
            tmp.replace(path)
            write_json(out/"history.json",history)
    return dict(recipe=recipe,epoch=epochs,sha256=sha(path),last=history[-1],
                validation=measure(model,data["holdout"]),training=measure(model,data["regression"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--prior",type=Path,default=Path("runs/g1_stride"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    p.add_argument("--epochs",type=int,default=EPOCHS)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,source = load_data(args.root,args.prior)
    print(source,flush=True)
    models = {}
    for label,seed in SEEDS.items():
        out = args.root/"train"/label
        models[label] = train(out,data,seed,source["index_sha256"],args.epochs,
                              args.resume and (out/"phase.pt").is_file())
    write_json(args.review/"fit.json",dict(data=source,models=models,torch=str(torch.__version__)))


if __name__=="__main__":
    main()
