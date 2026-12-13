"""Offline inference for one right-leg joint. Never imports or opens a hardware interface."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tools.assess_transfer import ARMS, outputs
from tools.fit_anchor_g1 import JOINTS
from tools.identify_servos import load
from tools.servo_rich import read_models, inputs

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    clock, cmd, q = [], [], []
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"time_ns","command_q","actual_q"}<=set(reader.fieldnames):
            raise ValueError("Expected time_ns, command_q, actual_q")
        for row in reader:
            t = int(row["time_ns"])
            if clock and t<=clock[-1]:
                raise ValueError("Non-monotone recorded time")
            clock.append(t)
            cmd.append(float(row["command_q"]))
            if t-clock[0]<1_000_000_000:
                q.append(float(row["actual_q"]))
    if not clock or clock[-1]-clock[0]<1_000_000_000:
        raise ValueError("The input must extend beyond calibration")
    relative = np.asarray([v-clock[0] for v in clock],dtype=np.int64)
    if (not np.isfinite(q).all() or not np.isfinite(cmd).all()
            or not np.any((relative>=200_000_000)&(relative<1_000_000_000))):
        raise ValueError("Missing finite initial calibration or commands")
    return relative,np.array(cmd),np.array(q)


def synthetic():
    t = np.arange(1250,dtype=np.int64)*2_000_000
    cmd = .025*np.sin(t*8.e-9)+.008*np.sin(t*13.e-9)
    return t,cmd,.8*cmd[:500]-.003


def predict_one(root,joint,t,u,prefix):
    v1,_ = load(root/"models")
    v2,_ = read_models(root/"rich",root/"models")
    results = outputs(t,u,prefix,v1[joint],v2[joint])
    use = t>=1_000_000_000
    data = {k:results[k].mean(1)[use] for k in ARMS}
    for k in ("actuator","residual"):
        features,_ = inputs(t,u,v2[joint]["physics"],k)
        z = features/np.asarray(v2[joint][k]["x_scale"])
        data[k+"_v2_input_clipped"] = (np.abs(z[use])>5.).any(1).astype(int)
    return dict(relative_ns=t[use],command_q=u[use],**data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"runs/g1_sysid")
    p.add_argument("--joint",choices=JOINTS,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input",type=Path)
    mode.add_argument("--demo",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    data = synthetic() if args.demo else read_csv(args.input)
    pred = predict_one(args.root,args.joint,*data)
    with args.output.open("x",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(pred)
        writer.writerows(zip(*pred.values()))
    print(args.joint,len(pred["relative_ns"]),"predictions after calibration",args.output)


if __name__=="__main__":
    main()
