"""Paired, offline scan stress on the seven frozen stride holdouts. Two native runs per case."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from cpp_deploy import run_sil
from tools import eval_stride as ev
from tools.eval_ascent import check, dump
from tools.servo_stress import require
from tools.stairs import sha

MATRIX = "8a8b9a81f497a8e9390db079e9ff1a9ea3b25a2a0b1227047d5e0a091c0a6a96"
EXTRA = ("--masked-scan", "--noise", "--dropout", "--occluded")
ROUTED = ("route_", "plan_")
RECIPE = dict(
  flags=list(EXTRA), policy_hz=50, physics_hz=500, seed="unchanged per course",
  gaussian_sigma=dict(gravity_component_before_renormalization=.005, gyro_rad_s=.02,
                      q_rad=.002, dq_rad_s=.05, scan_m=.01),
  scan_clip_m=[-.60, .50], independent_cell_drop_probability=.02, block_probability_per_scan=.15,
  block_shape=[3, 3], last_valid_hold_ms=40, missing_default_m=0,
  note="Simulated estimator noise and scan corruption, not a hardware fit. Masking is added on stairs.",
  routing="gap_route on the 63 recorded cells at policy ticks. Predicate only for default and specialist.",
)


def stressed(c):
  require(c["split"] == "holdout" and c["profile"] == "combined", "Expected combined holdout")
  flags = [f for f in c["flags"] if f not in EXTRA]
  return dict(c, flags=flags + list(EXTRA))


def decision_stats(gate, scene):
  """Count 50 Hz decisions, not all ten held copies. Preserve start and length of each active run."""
  gate = np.asarray(gate)
  require(gate.dtype == bool and gate.ndim == 1 and gate.size > 0, "Invalid route decisions")
  edges = np.flatnonzero(np.diff(gate, prepend=False, append=False)).reshape(-1, 2)
  runs = [[int(a), int(b-a)] for a, b in edges]
  return dict(frames=len(gate), selected_frames=int(gate.sum()), fraction=float(gate.mean()),
              switches=int(np.count_nonzero(np.diff(gate))), selected_runs_start_length=runs,
              longest_selected_frames=max((n for _, n in runs), default=0),
              non_gap_trigger_frames=int(gate.sum()) if scene != "gap" else 0)


def routing(trace, row):
  import torch
  from loco4d_policy import gap_route

  n = row["ticks"]
  require(trace.stat().st_size == n * run_sil.TRACE.itemsize and n > 0, "Truncated trace")
  frames = np.fromfile(trace, dtype=run_sil.TRACE)
  k = np.arange(n)
  require(np.array_equal(frames["now_us"], k*2000) and
          np.array_equal(frames["timestamp_us"], np.maximum(k-4, 0)*2000) and
          np.array_equal(frames["scan_timestamp_us"], k//10*20000), "Wrong trace clocks")
  require(all(np.isfinite(frames[field]).all() for field in frames.dtype.names), "Nonfinite trace")
  scans = frames["scan"]
  require((scans >= np.float32(-.60)).all() and (scans <= .50).all()
          and np.array_equal(scans, scans[k//10*10]), "Invalid or changing held scan")
  # The synchronous controller samples tick zero and every tenth tick, before physics integration.
  count = n - int(row["stop"])
  with torch.inference_mode():
    decisions = gap_route(torch.from_numpy(scans[:count:10].copy())).flatten().numpy()
  return dict(decision_stats(decisions, row["scene"]), routed=row["actor"].startswith(ROUTED))


def summarize(rows):
  index = {(r["actor"], r["case"]): r for r in rows}
  cases = [c for c in ev.matrix() if c["split"] == "holdout" and c["profile"] == "combined"]
  ev.old.audit.check_order(rows, ev.ACTORS, cases)

  def compare(part, fields):
    return dict(count=len(part), **{k: dict(
      reference=sum(r["reference"][k] for r in part), degraded=sum(r[k] for r in part),
      gained=[r["case"] for r in part if r[k] and not r["reference"][k]],
      lost=[r["case"] for r in part if not r[k] and r["reference"][k]]) for k in fields})

  counts = {}
  for name in sorted(ev.ACTORS):
    same_seed = "default_" + name.rsplit("_", 1)[-1]
    part = [index[name, c["case"]] for c in cases]
    gap = [r for r in part if r["scene"] == "gap"]
    other = [r for r in part if r["scene"] != "gap"]
    counts[name] = dict(
      all=compare(part, ("passed", "fall", "stop", "drop")),
      gap=compare(gap, ("passed", "clean_pass", "wall", "pit", "fall")),
      non_gap=compare(other, ("passed", "fall")),
      non_gap_csv=dict(
        reference_vs_default=sum(r["reference"]["csv_sha256"] == index[same_seed, r["case"]]["reference"]["csv_sha256"]
                                 for r in other),
        degraded_vs_default=sum(r["csv_sha256"] == index[same_seed, r["case"]]["csv_sha256"] for r in other),
        degraded_vs_reference=sum(r["csv_sha256"] == r["reference"]["csv_sha256"] for r in other)),
      route=dict(routed=name.startswith(ROUTED),
                 gap_frames=sum(r["route"]["frames"] for r in gap),
                 gap_selected=sum(r["route"]["selected_frames"] for r in gap),
                 gap_switches=sum(r["route"]["switches"] for r in gap),
                 non_gap_frames=sum(r["route"]["frames"] for r in other),
                 non_gap_triggers=sum(r["route"]["non_gap_trigger_frames"] for r in other),
                 non_gap_trigger_cases=[r["case"] for r in other if r["route"]["non_gap_trigger_frames"]]))
  return counts


def inputs(root, build):
  check(root/"matrix.json", MATRIX)
  doc = json.loads((root/"matrix.json").read_bytes())
  cases = doc["protocol"]["cases"]
  require(cases == ev.matrix(), "Unexpected matrix")
  for key, digest in ev.old.PINNED.items():
    check(build/key, digest)
  for script in (ev, ev.old, run_sil):
    path = Path(script.__file__)
    check(path, doc["protocol"]["hashes"][path.name])
  digest = sha(root/"summary.json")
  report = json.loads((root/"summary.json").read_bytes())
  require(report["complete"] and report["matrix_sha256"] == MATRIX and set(report["models"]) == ev.ACTORS
          and report["regression_matches"] == 156, "Wait for the completed eight-model evaluation")
  ev.old.audit.check_order(report["episodes"], ev.ACTORS, cases)
  for actor, record in report["models"].items():
    check(root/record["relative_path"], record["sha256"])
    check(root/actor/"meta.txt", record["meta_sha256"])
  selected = [c for c in cases if c["split"] == "holdout" and c["profile"] == "combined"]
  require(len(selected) == 7, "Wrong holdout count")
  for c in selected:
    check(root/(c["course"]+".mjb"), doc["scenes"][c["course"]]["sha256"])
  return doc, report, digest, selected


def run(root, build, out, evidence, jobs):
  import torch
  import loco4d_policy

  require(1 <= jobs <= 2, "At most two CPU jobs")
  require(not out.exists() and not evidence.exists(), "Choose new result paths")
  for path in (out, evidence):
    require(not path.resolve().is_relative_to(root.resolve()), "Do not write in the frozen evaluation")
  doc, report, digest, cases = inputs(root, build)
  models, scenes = report["models"], doc["scenes"]
  refs = {(r["actor"], r["case"]): r for r in report["episodes"]}
  script = Path(__file__)
  hashes = {script.name: sha(script), "loco4d_policy.py": sha(Path(loco4d_policy.__file__)), **ev.old.PINNED}
  protocol = dict(recipe=RECIPE, matrix_sha256=MATRIX, reference_summary_sha256=digest, hashes=hashes,
                  models={actor: m["sha256"] for actor, m in models.items()}, torch=str(torch.__version__))
  out.parent.mkdir(exist_ok=True, parents=True)
  with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
    stage = Path(tmp)/"noise"
    for name in models:
      (stage/name).mkdir(parents=True)

    def one(item):
      name, original = item
      c = stressed(original)
      key = c["case"]
      model, meta = root/models[name]["relative_path"], root/name/"meta.txt"
      ref = refs[name, key]
      baseline = ev.command_score(ev.old.measure(name, original, root/name/(key+".csv"),
          root/name/(key+".servo.json"), scenes, {}, ref["cpp"], verify=True))
      require(baseline == ref, f"Changed reference {name}/{key}")

      def native(folder):
        csv, servo, trace = (folder/(key+suffix) for suffix in (".csv", ".servo.json", ".bin"))
        command = dict(c, flags=c["flags"] + ["--trace", str(trace)])
        cpp = ev.old.simulate(build, root, model, meta, command, csv, servo)
        return csv, servo, trace, cpp

      csv, servo, trace, cpp = native(stage/name)
      row = ev.command_score(ev.old.measure(name, c, csv, servo, scenes, {}, cpp, verify=True))
      ev.verify_command(csv, row, scenes[c["course"]]["gaps_m"])
      # 'reference_passed' in eval_stride means legacy fixed-speed scoring, not paired baseline.
      row["legacy_fixed_speed_passed"] = row.pop("reference_passed")
      row["trace"] = f"{name}/{trace.name}"
      row["trace_sha256"] = sha(trace)
      row["route"] = routing(trace, row)
      row["reference"] = {k: ref[k] for k in
                          ("passed", "clean_pass", "wall", "pit", "fall", "stop", "drop", "csv_sha256", "servo_sha256")}
      with tempfile.TemporaryDirectory() as again:
        log, active, scans, stdout = native(Path(again))
        require(cpp == stdout, "Changed native stdout")
        check(log, row["csv_sha256"])
        check(active, row["servo_sha256"])
        check(scans, row["trace_sha256"])
      return row

    with ThreadPoolExecutor(max_workers=jobs) as pool:
      rows = list(pool.map(one, [(name, c) for name in sorted(models) for c in cases]))
    check(root/"summary.json", digest)
    check(root/"matrix.json", MATRIX)
    for name, info in models.items():
      check(root/info["relative_path"], info["sha256"])
      check(root/name/"meta.txt", info["meta_sha256"])
    for path in (script, Path(loco4d_policy.__file__)):
      check(path, hashes[path.name])
    summary = dict(**protocol, stats=summarize(rows), replay_matches=len(rows), ticks=sum(r["ticks"] for r in rows))
    dump(stage/"summary.json", dict(**summary, episodes=rows))
    stage.rename(out)
  evidence.parent.mkdir(parents=True, exist_ok=True)
  detail = [dict(actor=r["actor"], case=r["case"], scene=r["scene"], **r["route"]) for r in rows]
  dump(evidence, dict(**summary, summary_sha256=sha(out/"summary.json"), decisions=detail))
  return summary


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  torch.set_num_interop_threads(1)
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_stride/eval"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--output-dir", type=Path, default=Path("runs/g1_stride/noise"))
  p.add_argument("--evidence", type=Path, default=Path("review/g1-stride/noise.json"))
  p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = p.parse_args()
  summary = run(args.root, args.build_dir, args.output_dir, args.evidence, args.jobs)
  for actor, stats in summary["stats"].items():
    print(actor, stats["all"]["passed"], stats["gap"]["clean_pass"], stats["route"], stats["non_gap_csv"])
  print("Exact native replays", summary["replay_matches"], "physics ticks", summary["ticks"])
