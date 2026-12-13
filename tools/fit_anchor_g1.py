"""Offline black-box identification of G1 right leg command tracking on NVIDIA Anchor-Lab.

The response is a closed-loop input/output model. Its taps are NOT a transport
delay or isolated rotor parameters. tau_est is telemetry, not load-cell truth.
Run on the workstation with numpy and pyarrow. Raw data stays outside Git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.fetch_anchor_g1 import LOCK, SOURCE, recordings, verify

JOINTS = tuple("right_" + name for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
SIGNALS = ("command_q", "actual_q", "position_error", "dq", "tau_est")
LAGS_MS = np.arange(0, 201, 10)
PENALTIES = (.0001, .001, .01, .1, 1.)


def split(name):
  # Never split neighboring samples. Pose C, including all five motions, stays unseen.
  if "-pose-c-" in name:
    return "test"
  if "-pose-a-" not in name and "-pose-b-" not in name:
    raise ValueError("Unrecognized fixture pose")
  return "validation" if "-wave-chirp-" in name else "train"


def wide(t, codes, names, values):
  # Strict rectangularity without averaging repeated timestamps or inventing missing values.
  width = len(names)
  if not width or len(t) % width or len(set(names)) != width or not np.isfinite(values).all():
    raise ValueError("Incomplete or nonfinite record")
  columns = [names.index(j+"/"+f) for j in JOINTS for f in SIGNALS]
  clock = t.reshape(-1, width)
  ids = codes.reshape(-1, width)
  if (np.any(clock != clock[:, :1]) or np.any(np.diff(clock[:, 0]) <= 0)
      or np.any(ids != ids[:1]) or not np.array_equal(ids[0], np.arange(width))):
    raise ValueError("Nonmonotone, duplicate or unaligned fields")
  signals = values.reshape(-1, width)[:, columns].reshape(-1, len(JOINTS), len(SIGNALS))
  if np.max(abs(signals[:,:,0] - signals[:,:,1] - signals[:,:,2])) > 2.1e-6:
    raise ValueError("Inconsistent command, position and error")
  return clock[:,0] - clock[0,0], signals


def read(path):
  import pyarrow.parquet as pq
  table = pq.read_table(path, columns=["experiment", "time_ns", "field", "value"])
  if any(c.null_count for c in table.columns) or len(table.column("experiment").unique()) != 1:
    raise ValueError(f"Nulls or mixed experiments in {path}")
  fields = table.column("field").combine_chunks().dictionary_encode()
  t, x = wide(table.column("time_ns").to_numpy(), fields.indices.to_numpy(),
              fields.dictionary.to_pylist(), table.column("value").to_numpy())
  dt = np.diff(t) / 1e6
  return dict(file=path.name, experiment=table.column("experiment")[0].as_py(), split=split(path.name),
              fields=len(fields.dictionary), ticks=len(t), duration_s=float(t[-1]/1e9),
              median_dt_ms=float(np.median(dt)), max_dt_ms=float(dt.max()),
              over_4ms=int((dt > 4).sum())), t, x


def causal_indices(t_ns):
  if np.any(np.diff(t_ns) <= 0):
    raise ValueError("Non-increasing timestamps")
  start = int(np.searchsorted(t_ns, t_ns[0]+LAGS_MS[-1]*1_000_000))
  if start >= len(t_ns):
    raise ValueError("No complete FIR window")
  query = t_ns[start:, None] - LAGS_MS * 1_000_000
  return np.searchsorted(t_ns, query, side="right") - 1


def response(history, params):
  """Purely causal predictor, with one row of current and older commands per tick."""
  return history @ np.asarray(params["taps"]) + params["offset"]


def fit(train, validation):
  # Fit changes relative to the present command. Coefficients sum to one to
  # avoid fitting the absolute fixture angle as a per-pose calibration offset.
  x, q, dq, tau = train
  xv, qv, _, _ = validation
  u = x[:, 1:] - x[:, :1]
  y = q - x[:, 0]
  mu = u.mean(axis=0)
  gram = (u-mu).T @ (u-mu)
  rhs = (u-mu).T @ (y-y.mean())
  if not np.trace(gram) > 1e-9:
    raise ValueError("Unexcited joint")
  candidates = []
  for penalty in PENALTIES:
    beta = np.linalg.solve(gram + np.eye(len(mu))*penalty*np.trace(gram)/len(mu), rhs)
    result = dict(taps=[float(1-beta.sum()), *beta.tolist()], offset=float(y.mean() - mu@beta),
                  relative_penalty=penalty)
    candidates.append((float(np.mean((qv-response(xv, result))**2)), result))
  best = min(candidates, key=lambda pair: pair[0])[1]
  # Stronger comparator: fit a pure shift with an offset, entirely on training data.
  residual = q[:, None] - x
  lag = int(np.argmin(np.var(residual, axis=0)))
  best.update(shift_ms=int(LAGS_MS[lag]), shift_offset=float(residual[:, lag].mean()))
  features = np.column_stack([x[:,0]-q, -dq, np.ones_like(q)])
  coef, _, rank, _ = np.linalg.lstsq(features, tau, rcond=None)
  if rank != 3:
    raise ValueError("Torque features are degenerate")
  best.update(tau_regression=coef.tolist(), tau_constant=float(tau.mean()))
  return best


def evaluate(data, params):
  x, q, dq, tau = data
  a, b, c = params["tau_regression"]
  shift = np.searchsorted(LAGS_MS, params["shift_ms"])
  errs = dict(command=x[:,0]-q, shifted=x[:,shift]+params["shift_offset"]-q,
              fir=response(x,params)-q, tau_mean=params["tau_constant"]-tau,
              tau_model=a*(x[:,0]-q)-b*dq+c-tau)
  return {k:float(np.sqrt(np.mean(v*v))) for k,v in errs.items()}


def run(root, output):
  if output.exists():
    raise FileExistsError(output)
  trials = []
  for url, item in recordings():
    path = root/Path(item["path"]).name
    verify(path,item)
    meta, t, data = read(path)
    idx = causal_indices(t)
    trials.append((meta, idx, data))
  if len(set(m["experiment"] for m,*_ in trials)) != len(trials):
    raise ValueError("Repeated experiment across files")
  if [sum(m["split"] == s for m,*_ in trials) for s in ("train","validation","test")] != [8,2,5]:
    raise ValueError("Expected experiment-disjoint 8/2/5 protocol")
  results = []
  models = {}
  for j, joint in enumerate(JOINTS):
    by_file = []
    for meta, idx, data in trials:
      q = data[idx[:,0],j]
      by_file.append((meta, (data[idx,j,0], q[:,1], q[:,3], q[:,4])))

    def combine(group):
      return [np.concatenate(v) for v in zip(*(d for m,d in by_file if m["split"] == group))]

    params = fit(combine("train"), combine("validation"))
    models[joint] = dict(**params, test=evaluate(combine("test"),params))
    for m,d in by_file:
      results.append(dict(joint=joint, experiment=m["experiment"], split=m["split"], n=len(d[1]),
                          **evaluate(d,params)))
  metrics = {k:float(np.sqrt(np.mean([m["test"][k]**2 for m in models.values()])))
             for k in models[JOINTS[0]]["test"]}
  report = dict(source=SOURCE, revision=json.loads(LOCK.read_bytes())["revision"],
                license="Apache-2.0", units="source numeric units, not independently calibrated",
                protocol_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                lock_sha256=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                scope="right leg only, offline response, no hardware parameters",
                lags_ms=LAGS_MS.tolist(), trials=[m for m,*_ in trials], joints=models, test_rmse=metrics)
  output.mkdir(parents=True)
  (output/"model.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf-8")
  with (output/"scores.csv").open("x",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
  print("Held-out pose C",metrics)
  for name, model in models.items():
    print(name, model["test"])


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("recordings",type=Path)
  ap.add_argument("output",type=Path)
  args = ap.parse_args()
  run(args.recordings,args.output)
