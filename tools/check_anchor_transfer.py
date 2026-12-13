"""Frozen transfer test on distinct single-joint recordings, with and without prefix adaptation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from tools.fetch_anchor_g1 import SINGLE, recordings, verify
from tools.fit_anchor_g1 import JOINTS, LAGS_MS, causal_indices, read, response


def evaluate_trial(t, signal, params):
  idx = causal_indices(t)
  time = t[idx[:,0]]
  prefix = time < 1_000_000_000
  if prefix.sum() < 100 or (~prefix).sum() < 100:
    raise ValueError("Insufficient independent prefix or evaluation samples")
  u = signal[idx,0]
  q, v, tau = signal[idx[:,0],1], signal[idx[:,0],3], signal[idx[:,0],4]
  shift = np.searchsorted(LAGS_MS, params["shift_ms"])
  predictions = {"command":u[:,0], "shifted":u[:,shift]+params["shift_offset"], "fir":response(u,params)}
  metrics = {}
  for name, pred in predictions.items():
    error = pred-q
    # Remove one constant learned ONLY from the first second of that recording.
    # This absorbs load and posture; it is not an encoder calibration.
    offset = float(error[prefix].mean())
    metrics[name+"_offset"] = offset
    metrics[name] = float(np.sqrt(np.mean(error[~prefix]**2)))
    metrics[name+"_adapted"] = float(np.sqrt(np.mean((error[~prefix]-offset)**2)))
  a,b,c = params["tau_regression"]
  estimated = a*(u[:,0]-q) - b*v + c
  for k, err in (("tau_model",estimated-tau),("tau_mean",params["tau_constant"]-tau)):
    metrics[k] = float(np.sqrt(np.mean(err[~prefix]**2)))
  return dict(n=int((~prefix).sum()), **metrics)


def run(root, model, output):
  fitted = json.loads(model.read_bytes())
  if (fitted["lags_ms"] != LAGS_MS.tolist()
      or fitted["revision"] != json.loads(SINGLE.read_bytes())["revision"]):
    raise ValueError("Check the time basis and data revision")
  other = {r["experiment"] for r in fitted["trials"]}
  results = []
  for url, item in recordings(single=True):
    path = root / Path(item["path"]).name
    verify(path,item)
    match = re.fullmatch(r"g1-leg-single-joint-([a-z-]+)-multisine-pose-([abc])-.*",path.stem)
    joint = "right_"+match[1].replace("-","_")
    meta, t, x = read(path)
    if meta["experiment"] in other:
      raise ValueError("Record reused across experiments")
    other.add(meta["experiment"])
    trial = evaluate_trial(t, x[:, JOINTS.index(joint)], fitted["joints"][joint])
    results.append(dict(joint=joint,pose=match[2],experiment=meta["experiment"],**trial))
  if {(r["joint"],r["pose"]) for r in results} != {(j,p) for j in JOINTS for p in "abc"}:
    raise ValueError("Missing independent trial")
  names = ("command","shifted","fir","command_adapted","shifted_adapted","fir_adapted","tau_model","tau_mean")
  rmse = {k:float(np.sqrt(np.average([r[k]**2 for r in results], weights=[r["n"] for r in results]))) for k in names}
  report = dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), prefix_seconds=1,
                source_lock_sha256=hashlib.sha256(SINGLE.read_bytes()).hexdigest(),
                independent_trials=len(results), target_joint_ticks=sum(r["n"] for r in results),
                rmse=rmse, wins_over_adapted_command=sum(r["fir_adapted"]<r["command_adapted"] for r in results),
                wins_over_adapted_shift=sum(r["fir_adapted"]<r["shifted_adapted"] for r in results))
  output.mkdir(parents=True)
  with (output/"scores.csv").open("x",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
  (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
  print(json.dumps(report,indent=2))


if __name__=="__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  for key in ("recordings", "model", "output"):
    ap.add_argument(key,type=Path)
  args=ap.parse_args()
  run(args.recordings,args.model,args.output)
