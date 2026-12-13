"""Compare SIL right-leg observations with marginal ranges in the 15 physical bench files.

This is a distribution check, conditional on matching angle and velocity units,
axis signs and joint definitions. No parameter conversion or simulator update.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.fetch_anchor_g1 import recordings, verify
from tools.fit_anchor_g1 import JOINTS, read

KEYS = ("command_q", "actual_q", "position_error", "dq")


def load_native(path):
  with np.load(path,allow_pickle=False) as f:
    names = list(f["joint_names"].astype(str))
    if len(names)!=29 or len(set(names))!=29:
      raise ValueError("Non-unique policy joint mapping")
    ids = [names.index(j+"_joint") for j in JOINTS]
    if not np.array_equal(f["now_us"],f["timestamp_us"]) or not np.all(np.diff(f["now_us"])==2000):
      raise ValueError("Use synchronous 500 Hz traces only")
    u,q,v = (f[k][:,ids] for k in ("q_des","q","dq"))
    if not all(np.isfinite(x).all() for x in (u,q,v)):
      raise ValueError("Invalid values in trace")
    return np.stack([u,q,u-q,v],axis=-1)


def compare(raw, candidate, output):
  chunks=[]
  for url,item in recordings():
    file=raw/Path(item["path"]).name
    verify(file,item)
    _,_,values=read(file)
    chunks.append(values[:,:,:len(KEYS)])
  limits=np.quantile(np.concatenate(chunks),[0,.005,.995,1],axis=0)
  summary=candidate/"summary.json"
  actor=candidate.parent/"models/actor_replay.json"
  report=json.loads(summary.read_bytes())
  proof=json.loads(actor.read_bytes())
  if not report["complete"] or not proof["passed"] or proof["report_sha256"]!=hashlib.sha256(summary.read_bytes()).hexdigest():
    raise ValueError("Trace source is not verified")
  hashes={r["trace"]:r["trace_sha256"] for r in proof["episodes"]}
  rows=[]
  for trial in report["episodes"]:
    if trial["profile"]!="imu":
      continue
    name=trial["trace"]
    if hashlib.sha256((candidate/name).read_bytes()).hexdigest()!=hashes[name]:
      raise ValueError("Trace changed")
    x=load_native(candidate/name)
    outside=(x<limits[0]) | (x>limits[-1])
    unusual=(x<limits[1]) | (x>limits[2])
    print(name, "joint-ticks outside range by field", np.round(outside.mean(axis=(0,1)),4),
          "any field", round(float(outside.any(axis=2).mean()),4))
    for j,joint in enumerate(JOINTS):
      for k,signal in enumerate(KEYS):
        rows.append(dict(trace=name,joint=joint,signal=signal,n=len(x),bench_min=limits[0,j,k],
                         bench_max=limits[-1,j,k],bench_p005=limits[1,j,k],bench_p995=limits[2,j,k],
                         sil_min=float(x[:,j,k].min()),sil_max=float(x[:,j,k].max()),
                         outside=int(outside[:,j,k].sum()),outside_central99=int(unusual[:,j,k].sum())))
  if len(rows)!=4*len(JOINTS)*len(KEYS):
    raise ValueError("Expected four nominal SIL trajectories")
  with output.open("x",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  for arg in ("recordings","candidate","output"):
    parser.add_argument(arg,type=Path)
  args=parser.parse_args()
  compare(args.recordings,args.candidate,args.output)
