"""Compare locked command excitation with replayed G1 stair targets. CPU only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from cpp_deploy.run_sil import TRACE
from tools.anchor_history import SPLIT_MS
from tools.fetch_anchor_g1 import LOCK, SINGLE, recordings, verify
from tools.fit_anchor_g1 import JOINTS

COMMAND = ("command_q",)
LABELS = ("actual_q", "dq", "position_error", "tau_est", "ddq", "temperature_0", "temperature_1", "voltage")
FEATURES = ("target", "delta20", "position", "error", "velocity")
FROZEN = "e4b4acd0eb9da3fef7674364527ca8826f5fd0f2b3dea977bfea18273aa84d76"


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def signals(path, *, response_origin=None):
  """Command projection by default. Only A/B single-joint development windows may access responses."""
  import pyarrow.parquet as pq
  labels = response_origin is not None
  if labels and not re.fullmatch(r"g1-leg-single-joint-.*-pose-[ab]-.*\.parquet", path.name):
    raise ValueError("Response access forbidden for this recording")
  keys = LABELS if labels else COMMAND
  names = [joint + "/" + key for joint in JOINTS for key in keys]
  filters = [("field", "in", names)]
  if labels:
    filters = [filters + [("time_ns", ">=", response_origin + lo*10**6),
                         ("time_ns", "<", response_origin + hi*10**6)] for lo, hi in SPLIT_MS["fit"]]
  table = pq.read_table(path, columns=["time_ns", "field", "value"], filters=filters, use_threads=False)
  codes = table["field"].combine_chunks().dictionary_encode()
  width = len(names)
  order = codes.dictionary.to_pylist()
  t = table["time_ns"].to_numpy().reshape(-1, width)
  values = table["value"].to_numpy().reshape(-1, width)
  if (not len(t) or any(c.null_count for c in table.columns) or not np.all(t == t[:, :1])
      or set(names) != set(order) or not np.all(codes.indices.to_numpy().reshape(-1, width) == np.arange(width))
      or not (np.diff(t[:, 0]) > 0).all() or not np.isfinite(values).all()):
    raise ValueError("Incomplete, unordered or invalid sample")
  return t[:, 0], values[:, [order.index(n) for n in names]].reshape(len(t), 6, len(keys))


def windows(t, pose):
  relative = t - t[0]
  return [np.flatnonzero((relative >= a*10**6) & (relative < b*10**6))
          for a, b in SPLIT_MS["test" if pose == "c" else "fit"]]


def features(t, u, q=None, v=None):
  """Last command at or before t−20 ms. Never join separated bursts or extrapolate across a wide gap."""
  lag = np.searchsorted(t, t - 20_000_000, side="right") - 1
  keep = (lag >= 0) & (t - t[lag] <= 24_000_000)
  columns = [u, u - u[lag]]
  if q is not None:
    columns += [q, u - q, v]
  return np.stack(columns, axis=2)[keep]


def clocks(chunks):
  delta = np.concatenate(chunks) / 1e6
  return dict(intervals=len(delta), min_ms=float(delta.min()), p50_ms=float(np.median(delta)),
              p99_ms=float(np.quantile(delta, .99)), max_ms=float(delta.max()),
              below_1ms=int(sum(delta < 1)), above_4ms=int(sum(delta > 4)))


def coupling(changes):
  n = np.concatenate(changes)
  return dict(intervals=len(n), changed=int(np.count_nonzero(n)), multiple=int(np.count_nonzero(n >= 2)),
              all_six=int(np.count_nonzero(n == 6)))


def coverage(x, bands):
  """Range checks by joint, retaining gaps between the two fixture angle ranges."""
  if not len(x) or x.shape[1] != 6 or not np.isfinite(x).all():
    raise ValueError("Expected finite six-joint samples")
  width = x.shape[-1]
  inside = [(x >= box[0, :, :width]) & (x <= box[1, :, :width]) for box in bands]
  outside = ~np.logical_or.reduce(inside)
  any_box = np.logical_or.reduce([hit.all(axis=2) for hit in inside])
  return dict(samples=len(x), joint_samples=len(x)*6,
              outside_by_feature=dict(zip(FEATURES[:width], outside.sum(axis=(0, 1)).tolist())),
              outside_by_joint=dict(zip(JOINTS, outside.sum(axis=0).tolist())),
              outside_joint_box=int((~any_box).sum()),
              outside_any_joint=int((~any_box).any(axis=1).sum()),
              abs_p99=dict(zip(FEATURES[:width], np.quantile(abs(x), .99, axis=(0, 1)).tolist())))


def bench(root):
  develop = {"a": {}, "b": {}}
  holdout, multi = {}, []
  intervals = {k: [] for k in ("a", "b", "c", "multi")}
  changes = {k: [] for k in intervals}
  for single in (True, False):
    for _, item in recordings(single):
      path = root / ("single" if single else "anchor") / Path(item["path"]).name
      verify(path, item)
      t, u = signals(path)
      u = u[:, :, 0]
      pose = re.search("-pose-([abc])-", path.name)[1] if single else "multi"
      parts = windows(t, pose) if single else [np.arange(len(t))]
      for ids in parts:
        intervals[pose].append(np.diff(t[ids]))
        changes[pose].append((abs(np.diff(u[ids], axis=0)) > 1e-6).sum(axis=1))
      if not single:
        multi.append(features(t, u))
        continue
      joint = "right_" + re.search(r"single-joint-(.*?)-multisine", path.name)[1].replace("-", "_")
      j = JOINTS.index(joint)
      if pose == "c":
        holdout[joint] = np.concatenate([features(t[ix], u[ix])[:, j] for ix in parts])
        continue
      time, y = signals(path, response_origin=int(t[0]))
      selected = np.concatenate(parts)
      if not np.array_equal(time, t[selected]) or not np.allclose(u[selected] - y[:, :, 0], y[:, :, 2],
                                                                   atol=2.1e-6, rtol=0):
        raise ValueError("Unaligned position or inconsistent error channel")
      values, other = [], np.arange(6) != j
      for ix, rows in zip(parts, np.split(y, [len(parts[0])])):
        values.append(features(t[ix], u[ix], rows[:, :, 0], rows[:, :, 1])[:, j])
      x = np.concatenate(values)
      active = u[selected, j]
      q = y[:, :, 0]
      if np.ptp(active) == 0 or np.ptp(q[:, j]) == 0:
        raise ValueError("Missing intended excitation")
      develop[pose][joint] = dict(
        samples=len(x), limits=np.array([x.min(axis=0), x.max(axis=0)]).tolist(),
        target_actual_corr=float(np.corrcoef(active, q[:, j])[0, 1]),
        other_target_max_span=float(np.ptp(u[selected][:, other], axis=0).max()),
        other_position_max_span=float(np.ptp(q[:, other], axis=0).max()),
        other_velocity_rms_ratio=float(np.linalg.norm(y[:, other, 1])/np.linalg.norm(y[:, j, 1])),
        ddq_nonzero=int(np.count_nonzero(y[:, :, 4])),
        telemetry={key: [float(y[:, j, k].min()), float(y[:, j, k].max())] for k, key in enumerate(LABELS[3:], 3)})
  bands = [np.stack([develop[p][j]["limits"] for j in JOINTS], axis=1) for p in ("a", "b")]
  if len(multi) != 15 or set(holdout) != set(JOINTS):
    raise ValueError("Incomplete recordings")
  c_out = {}
  for j, name in enumerate(JOINTS):
    x = holdout[name]
    hits = [(x >= b[0, j, :2]) & (x <= b[1, j, :2]) for b in bands]
    c_out[name] = dict(samples=len(x), outside_target=int((~np.logical_or.reduce(hits)[:, 0]).sum()),
                       outside_box=int((~np.logical_or.reduce([v.all(axis=1) for v in hits])).sum()))
  return dict(development=develop, clocks={k: clocks(v) for k, v in intervals.items()},
              command_changes={k: coupling(v) for k, v in changes.items()},
              c_commands=c_out, multi_commands=coverage(np.concatenate(multi), bands)), bands


def align(trace, seq, delay, ids, default):
  """Align the accepted packet with contemporaneous q,dq by removing sensor FIFO delay offline."""
  now = np.arange(len(seq)) * 2000
  if (not len(trace) or not np.array_equal(trace["now_us"], now)
      or not np.array_equal(trace["timestamp_us"], np.maximum(0, now - delay*2000))
      or not np.array_equal(seq, np.maximum(0, np.arange(len(seq)) + 1 - delay))):
    raise ValueError("Unexpected clocks or transport sequence")
  # The frozen profiles use equal state and command delays. Exclude trailing
  # rows whose matching state would arrive after termination.
  u = np.vstack((default, trace["q_des"]))[seq][:, ids]
  n = len(trace) - delay
  return now[:n]*1000, u[:n], trace["q"][delay:, ids], trace["dq"][delay:, ids]


def stairs(root, build, wsl, jobs, bands):
  base = root / "eval"
  doc = json.loads((base / "matrix.json").read_bytes())
  report = json.loads((base / "summary.json").read_bytes())
  if sha(base / "matrix.json") != FROZEN or not report["complete"] or report["matrix_sha256"] != FROZEN:
    raise ValueError("Expected the frozen alignment evaluation")
  prefix = ["wsl.exe", "--cd", str(Path.cwd()), "--exec"] if wsl else []
  for file in ("g1_cpp_sim", "libg1_controller.so"):
    digest = subprocess.check_output([*prefix, "sha256sum", f"{build}/{file}"], text=True).split()[0]
    if digest != doc["protocol"]["hashes"][file]:
      raise ValueError("Changed C++ executable or library")
  cases = {c["case"]: c for c in doc["protocol"]["cases"] if c["scene"] == "stairs" and c["profile"] in ("clean", "fixed")}
  actors = ("control_s1", "timed_s2")
  refs = {(r["actor"], r["case"]): r for r in report["episodes"]}
  paths = {}
  for actor in actors:
    model, meta = root / "models" / actor / "perceptive.onnx", base / actor / "meta.txt"
    check = report["models"][actor]
    if (sha(model), sha(meta)) != (check["sha256"], check["meta_sha256"]):
      raise ValueError("Model or metadata hash mismatch")
    fields = dict(s.split("=", 1) for s in meta.read_text().splitlines())
    ids = [fields["joint_names"].split(",").index(j + "_joint") for j in JOINTS]
    paths[actor] = model, meta, ids, np.array(fields["default_joint_pos"].split(","), dtype=np.float32)
  for course in {c["course"] for c in cases.values()}:
    if sha(base / f"{course}.mjb") != doc["scenes"][course]["sha256"]:
      raise ValueError("Changed stair geometry")

  def replay(job):
    actor, key = job
    c = cases[key]
    model, meta, ids, default = paths[actor]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
      csv, trace = Path(tmp)/"out.csv", Path(tmp)/"in.bin"
      args = [base / (c["course"] + ".mjb"), model, meta, c["duration_s"], c["speed_cm_s"]/100,
              0, 0, .73, csv, *c["flags"], "--trace", trace]
      native = [os.path.relpath(x).replace(os.sep, "/") if isinstance(x, Path) else str(x) for x in args]
      subprocess.run([*prefix, f"{build}/g1_cpp_sim", *native], stdout=subprocess.PIPE, check=True)
      if sha(csv) != refs[job]["csv_sha256"]:
        raise ValueError(f"Changed telemetry for {job}")
      frames = np.fromfile(trace, dtype=TRACE)
      with csv.open() as f:
        col = next(f).strip().split(",").index("packet_seq")
        seq = np.loadtxt(f, delimiter=",", usecols=col, dtype=np.int64)
      t, u, q, v = align(frames, seq, 4 if c["profile"] == "fixed" else 0, ids, default)
      return features(t, u, q, v), (abs(np.diff(u, axis=0)) > 1e-6).sum(axis=1)

  groups = {}
  jobs_list = [(actor, case) for actor in actors for case in cases]
  with ThreadPoolExecutor(jobs) as pool:
    for (actor, case), result in zip(jobs_list, pool.map(replay, jobs_list)):
      groups.setdefault(actor + "_" + cases[case]["profile"], []).append(result)
  return {k: dict(trials=len(v), changes=coupling([n for _, n in v]),
                  **coverage(np.concatenate([x for x, _ in v]), bands)) for k, v in groups.items()}


def main(args):
  result, bands = bench(args.data)
  result.update(revision=json.loads(LOCK.read_bytes())["revision"], features=FEATURES, windows_ms=SPLIT_MS,
                locks={p.name: sha(p) for p in (SINGLE, LOCK)}, matrix_sha256=FROZEN,
                evaluation_sha256=sha(args.root / "eval/summary.json"),
                stairs=stairs(args.root, args.build_dir, args.wsl, args.jobs, bands))
  content = json.dumps(result, indent=2, allow_nan=False) + "\n"
  if args.output.exists():
    if json.loads(args.output.read_bytes()) != json.loads(content):
      raise ValueError("Existing report differs")
  else:
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
      f.write(content)
  print("Verified", args.output, sha(args.output))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=Path, default=Path("runs/g1_external"))
  p.add_argument("--root", type=Path, default=Path("runs/g1_alignment"))
  p.add_argument("--build-dir", required=True)
  p.add_argument("--output", type=Path, default=Path("review/g1-servo-data.json"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
  p.add_argument("--wsl", action="store_true", help="Run the Linux binary from Windows Python")
  main(p.parse_args())
