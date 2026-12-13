"""Multi-wave experiment. The physical core remains frozen across both generations.

The data-only model sees command changes and excursions from the start of each
record. The residual also sees the predicted physical displacement and recent
increments of that displacement. No measured state after calibration is an input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import anchor_history as ah, servo_network as nn1, servo_transfer as transfer
from tools.fetch_anchor_g1 import verify
from tools.fit_anchor_g1 import JOINTS, read
from tools.identify_servos import load, raw_physics, single_paths
from tools.stairs import sha

LAGS = (4, 8, 12, 16, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250, 300, 400, 600)
STATE_LAGS = (8, 20, 50, 100)
BUDGET = 60
ARMS = ("actuator","residual")


def increments(t, a, ages):
    idx = np.searchsorted(t, t[:,None] - np.asarray(ages)*1_000_000, side="right") - 1
    return a[idx.clip(min=0)] - a[:,None]


def inputs(t,u,servo,arm):
    """Hard left padding at u[0]. q_model uses only the current and past input."""
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if (t.dtype!=np.int64 or t.ndim!=1 or t.shape!=u.shape or not len(t)
            or t[0]!=0 or np.any(t[1:]<=t[:-1]) or not np.isfinite(u).all()):
        raise ValueError("Invalid command stream")
    parts = [(u-u[0])[:,None],increments(t,u,LAGS)]
    base = u
    if arm=="residual":
        base = raw_physics(t,u,servo)
        parts.extend([(base-base[0])[:,None],increments(t,base,STATE_LAGS)])
    return np.column_stack(parts), base


def select_record(t,u,q,servo,arm,multisine,n=2048):
    x, base = inputs(t,u,servo,arm)
    cal = np.flatnonzero((t>=nn1.START)&(t<nn1.SECOND))
    rows = np.flatnonzero(ah.window(t,"fit") if multisine else t>=nn1.SECOND)
    if len(cal)<64 or len(rows)<n:
        raise ValueError("Short experiment")
    # Equal weight per waveform, no random row split. All prefix samples enter
    # the offset and each new recording starts with independent dynamic state.
    idx = rows[np.linspace(0,len(rows)-1,n,dtype=int)]
    y = q-base
    return x[cal], x[idx], y[idx]-y[cal].mean()


def train_branch(a,b,epochs=BUDGET,seeds=nn1.SEEDS):
    import torch
    from torch import nn

    sx = np.maximum(np.vstack([m[1] for m in a]).std(0),1e-6)
    sy = np.std(np.concatenate([m[2] for m in a]))
    if not sy>1e-9 or not np.isfinite(sx).all() or not seeds or epochs<1:
        raise ValueError("Degenerate training data")
    def batch(rows):
        def z(x):
            return torch.from_numpy(np.clip(x/sx,-5.,5.).astype(np.float32))
        cal = z(np.vstack([m[0] for m in rows]))
        segments = [len(m[0]) for m in rows]
        x = z(np.vstack([m[1] for m in rows]))
        y = torch.tensor(np.concatenate([m[2] for m in rows])/sy,dtype=torch.float32)
        labels = torch.repeat_interleave(torch.arange(len(rows)),torch.tensor([len(m[2]) for m in rows]))
        return (cal, segments, x, y, labels)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.skip = nn.Linear(len(sx),1,bias=False)
            self.net = nn.Sequential(nn.Linear(len(sx),32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),
                                     nn.Linear(16,1,bias=False))
            nn.init.zeros_(self.skip.weight)
            nn.init.zeros_(self.net[-1].weight)

        def forward(self, x):
            return (self.skip(x)+self.net(x)).squeeze(-1)

        def error(self,cal,segments,x,y,labels,ids):
            offsets = torch.stack([s.mean() for s in self(cal).split(segments)])
            return self(x[ids])-offsets[labels[ids]]-y[ids]

    train, valid = batch(a), batch(b)
    members = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002)
        best, curve = None, []
        for epoch in range(1,epochs+1):
            for ids in torch.randperm(len(train[2])).split(1024):
                opt.zero_grad(set_to_none=True)
                loss = net.error(*train, ids).square().mean()
                loss.backward()
                opt.step()
            if epoch in (1,epochs) or epoch%3==0:
                with torch.no_grad():
                    val = float(net.error(*valid,slice(None)).square().mean().sqrt())*float(sy)
                if not np.isfinite(val):
                    raise ValueError("Divergence")
                curve.append([epoch,val])
                if best is None or val<best["b_rmse"]:
                    best = dict(epoch=epoch,b_rmse=val,weights={k:w.tolist() for k,w in net.state_dict().items()})
        diffs = []
        for cal, x, y in b:
            pred = nn1.correction(np.clip(np.vstack([cal,x])/sx,-5.,5.),best["weights"])*sy
            diffs.append(pred[len(cal):]-pred[:len(cal)].mean()-y)
        if abs(ah.rmse(np.concatenate(diffs))-best["b_rmse"])>1e-7:
            raise ValueError("Unexpected serialized network output")
        members.append(dict(seed=seed,curve=curve,**best))
    return dict(x_scale=sx.tolist(),y_scale=float(sy),members=members)


def predict(t,u,prefix_q,config,arm):
    x, base = inputs(t,u,config["physics"],arm)
    model = config[arm]
    scale = np.asarray(model["x_scale"])
    if (scale.shape!=(x.shape[1],) or np.any(scale<=0) or not np.isfinite(scale).all()
            or [m["seed"] for m in model["members"]]!=list(nn1.SEEDS)):
        raise ValueError("Unexpected network normalization or seed set")
    z = np.clip(x/scale,-5.,5.)
    return np.column_stack([nn1.calibrate(t,base+model["y_scale"]*nn1.correction(z,m["weights"]),prefix_q)
                            for m in model["members"]])


def recipe():
    return dict(schema=2, transfer_lock=ah.digest(transfer.LOCK),
                code={p.name:ah.digest(p) for p in (Path(__file__),Path(transfer.__file__))},
                lags_ms=list(LAGS), state_ms=list(STATE_LAGS), budget=BUDGET,
                samples_per_wave=2048, seeds=list(nn1.SEEDS), fitting="A", selection="B",
                waves=["multisine","step","slow-ramp","varying-amp"], final="C sine-sweep and chirp")


def read_models(dest,v1):
    old, base = load(v1)
    info = json.loads((dest/"manifest.json").read_bytes())
    if (info["recipe"]!=recipe() or sha(v1/"manifest.json")!=info["parent_sha256"]
            or len({r["experiment"] for r in info["trials"]})!=48 or set(info["models"])!=set(JOINTS)):
        raise ValueError("Changed training or sources")
    models = {}
    for name in JOINTS:
        p = dest/f"{name}.json"
        if sha(p)!=info["models"][name]:
            raise ValueError("Modified weights")
        cfg = json.loads(p.read_bytes())
        if cfg["physics"]!=old[name]["physics"]:
            raise ValueError("Physical core changed")
        models[name] = cfg
    return models,info


def train(data,v1,dest):
    import pyarrow as pa
    import torch
    pa.set_cpu_count(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old,_ = load(v1)
    paths = single_paths(data/"single")
    paths = {(j,"multisine",p):entry for (j,p),entry in paths.items() if p!="c"}
    for j,w,p,_,entry in transfer.records():
        if p in ("a","b"):
            paths[j,w,p] = (data/"servo_transfer"/Path(entry["path"]).name,entry)
    dest.mkdir(parents=True,exist_ok=False)
    info = dict(recipe=recipe(),parent_sha256=sha(v1/"manifest.json"),trials=[],models={})
    seen = set()
    for jid,joint in enumerate(JOINTS):
        physics = old[joint]["physics"]
        model = {"physics":physics}
        sets = {"a":[],"b":[]}
        for pose in sets:
            for wave in info["recipe"]["waves"]:
                path, item = paths[joint,wave,pose]
                verify(path,item)
                meta,t,x = read(path)
                if meta["experiment"] in seen:
                    raise ValueError("Repeated development trial")
                seen.add(meta["experiment"])
                info["trials"].append(dict(experiment=meta["experiment"],sha256=item["sha256"],joint=joint,
                                           file=path.name,wave=wave,pose=pose))
                keep = t<62_000_000_000 if wave=="multisine" else np.ones(len(t),dtype=bool)
                sets[pose].append((t[keep],x[keep,jid,0],x[keep,jid,1],wave=="multisine"))
        for arm in ARMS:
            a,b = ([select_record(t,u,q,physics,arm,ms) for t,u,q,ms in sets[pose]] for pose in "ab")
            model[arm] = train_branch(a,b)
            print(joint,arm,[round(m["b_rmse"],6) for m in model[arm]["members"]],flush=True)
        output = dest/f"{joint}.json"
        ah.save(output,model)
        info["models"][joint] = sha(output)
    ah.save(dest/"manifest.json",info)
    read_models(dest,v1)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("runs/g1_external"))
    parser.add_argument("--v1",type=Path,default=Path("runs/g1_sysid/models"))
    parser.add_argument("--output",type=Path,default=Path("runs/g1_sysid/rich"))
    args = parser.parse_args()
    train(args.data,args.v1,args.output)
