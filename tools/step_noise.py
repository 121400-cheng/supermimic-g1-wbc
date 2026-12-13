"""Repeat 48 degraded STEP holdouts and measure corrections against each actor's own sensor history."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from tools import check_step as audit, eval_step as ev, stride_noise as noise
from tools.eval_ascent import check, dump
from tools.servo_stress import require
from tools.stairs import sha

CASES = [c for c in ev.matrix() if (c["split"], c["profile"]) == ("holdout", "combined")]
RECIPE = dict(noise.RECIPE, routing="STEP contiguous opening, visible far deck and command gate at 50 Hz. "
              "Active correction is measured separately from the scan predicate.")


def observed(frames, default):
  from tools.verify_actor_traces import _history
  n = len(frames)
  k = np.arange(n)
  require(n and np.array_equal(frames["now_us"], k*2000) and
          np.array_equal(frames["timestamp_us"], np.maximum(0, k-4)*2000) and
          np.array_equal(frames["scan_timestamp_us"], k//10*20000), "Unexpected sensor clock")
  scan = frames["scan"]
  require(np.array_equal(scan, scan[k//10*10]) and (scan >= np.float32(-.60)).all() and (scan <= .5).all(),
          "Changed or invalid held scan")
  decisions = frames[::10]
  obs = audit.pack(_history(frames, frames["raw_action"], default), decisions["cmd"], decisions["scan"])
  require(np.isfinite(obs).all(), "Nonfinite observation")
  return obs, decisions


def corrections(obs, decisions, default, scale, reference, model, lift_gain, reach_gain):
  import torch
  from step_policy import corrections as adjust, leg_delta
  with torch.inference_mode():
    x = torch.from_numpy(obs)
    phase = model(x)
    target, lift, reach = adjust(phase, x[:, 934:], x[:, 930:934], lift_gain, reach_gain)
    delta = leg_delta(lift, reach).numpy()
  diag = dict(action=reference+delta/scale, base=reference, delta_rad=delta, phase=phase.numpy(),
              target_x=target.numpy(), lift_rad=lift.numpy(), reach_rad=reach.numpy())
  result = audit.actions(diag, decisions["raw_action"], decisions["q_des"], default, scale,
                         lift_only=reach_gain == 0.)
  gate = audit.scan_gate(obs)
  require(not (np.abs(delta[~gate]) > audit.EPS).any(), "Correction outside the scan and command gate")
  actual = decisions["q_des"]-(default+reference*scale)
  result.update(max_deployed_delta_rad=float(np.abs(actual).max()),
                max_deployed_delta_error_rad=float(np.abs(actual-delta).max()))
  require(result["max_deployed_delta_rad"] <= .1401 and result["max_deployed_delta_error_rad"] <= 1e-4,
          "Unexpected deployed correction")
  return result


def inspect(replay, actor, sessions, predictors, gains, scene):
  frames, default, scale, _ = replay
  obs, sampled = observed(frames, default)
  raw = sampled["raw_action"]
  err = audit.check_actions(sessions[actor], obs, raw)
  pair = actor[-2:]
  gate = noise.decision_stats(audit.scan_gate(obs), scene)
  if actor in ev.BASES:
    target_error = float(np.abs(default+raw*scale-sampled["q_des"]).max())
    require(target_error <= 1e-4, "Invalid baseline action scaling")
    result = dict(frames=len(raw), active_frames=0, lift_frames=0, reach_frames=0, target_frames=0,
                  max_target_error_rad=target_error, max_deployed_delta_rad=0., max_deployed_delta_error_rad=0.,
                  max_delta_rad=0., max_step_rad=float(np.abs(np.diff(raw, axis=0)*scale).max(initial=0)))
  else:
    base = sessions["base_"+pair]
    key = base.get_inputs()[0].name
    reference = np.concatenate([base.run(None, {key: v[None]})[0] for v in obs])
    result = corrections(obs, sampled, default, scale, reference, predictors[pair], gains["lift_gain"],
                         gains["reach_gain"] if actor.startswith("step_") else 0.)
  return dict(result, max_onnx_error=err, gate_frames=gate["selected_frames"], gate_switches=gate["switches"],
              longest_gate_frames=gate["longest_selected_frames"])


def summarize(rows):
  ev.stride.old.audit.check_order(rows, ev.ACTORS, CASES)
  lookup = {(r["actor"], r["case"]): r for r in rows}
  summary = {}
  for name in sorted(ev.ACTORS):
    part = [lookup[name, c["case"]] for c in CASES]
    gaps = [r for r in part if r["scene"] == "gap"]
    other = [r for r in part if r["scene"] != "gap"]

    def change(group, metric):
      return dict(reference=sum(r["reference"][metric] for r in group), degraded=sum(r[metric] for r in group),
                  gained=[r["case"] for r in group if r[metric] and not r["reference"][metric]],
                  lost=[r["case"] for r in group if not r[metric] and r["reference"][metric]])

    def counts(group):
      return {k: sum(r["actions"][k] for r in group) for k in
              ("frames", "gate_frames", "gate_switches", "active_frames", "lift_frames", "reach_frames", "target_frames")}

    summary[name] = dict(
      all={k: change(part, k) for k in ("passed", "fall", "stop", "drop")},
      gap={k: change(gaps, k) for k in ("passed", "fall", "wall", "pit", "clean_pass")},
      nongap_passed=change(other, "passed"), gap_actions=counts(gaps), nongap_actions=counts(other),
      nongap_same_csv_as_base=sum(r["csv_sha256"] == lookup["base_"+name[-2:], r["case"]]["csv_sha256"]
                                  for r in other),
      **{k: max(r["actions"][k] for r in part) for k in
         ("max_onnx_error", "max_target_error_rad", "max_deployed_delta_error_rad",
          "max_delta_rad", "max_deployed_delta_rad", "max_step_rad")})
  return summary


def run(root, build, out, evidence, jobs):
  import torch
  import step_policy
  from tools.check_stride import capture
  from tools.export_step import session

  folder = root/"eval"
  require(1 <= jobs <= 2 and not out.exists() and not evidence.exists(), "Use new output paths and 1–2 jobs")
  require(not any(p.resolve().is_relative_to(folder.resolve()) for p in (out, evidence)), "Frozen eval is read-only")
  check(folder/"matrix.json", audit.MATRIX)
  digest = sha(folder/"summary.json")
  report = json.loads((folder/"summary.json").read_bytes())
  doc = json.loads((folder/"matrix.json").read_bytes())
  models = report["models"]
  require(report["complete"] and report["matrix_sha256"] == audit.MATRIX and set(models) == ev.ACTORS
          and doc["protocol"]["cases"] == ev.matrix() and len(CASES) == 8, "Incomplete evaluation")
  ev.stride.old.audit.check_order(report["episodes"], ev.ACTORS, ev.matrix())
  for key, h in ev.stride.old.PINNED.items():
    check(build/key, h)
  for c in CASES:
    check(folder/(c["course"]+".mjb"), doc["scenes"][c["course"]]["sha256"])
  refs = {(r["actor"], r["case"]): r for r in report["episodes"]}
  gains = json.loads((root/"gains.json").read_bytes())
  sessions, predictors = {}, {}
  for pair in ("s1", "s2"):
    path = root/"train"/pair/"phase.pt"
    check(path, gains["predictors"][pair])
    model = step_policy.PhaseModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    predictors[pair] = model.eval()
  for name, info in models.items():
    model = folder/info["relative_path"]
    check(model, info["sha256"])
    check(folder/name/"meta.txt", info["meta_sha256"])
    sessions[name] = session(model)
    if name not in ev.BASES:
      props = sessions[name].get_modelmeta().custom_metadata_map
      require(props["step_name"] == name and props["step_phase_sha256"] == gains["predictors"][name[-2:]]
              and props["step_base_sha256"] == models["base_"+name[-2:]]["sha256"]
              and props["step_policy_sha256"] == sha(Path(step_policy.__file__))
              and float(props["step_lift_gain"]) == gains["lift_gain"]
              and float(props["step_reach_gain"]) == (0. if name.startswith("lift_") else gains["reach_gain"]),
              "Mismatched STEP provenance")
  out.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
    stage = Path(tmp)/"noise"
    for name in models:
      (stage/name).mkdir(parents=True)

    def trial(item):
      name, original = item
      key = original["case"]
      ref = refs[name, key]
      scenes = doc["scenes"]
      saved = ev.measure(name, original, folder/name/(key+".csv"), folder/name/(key+".servo.json"),
                         scenes, {}, ref["cpp"], True)
      require(saved == ref, f"Changed reference {name}/{key}")
      c = noise.stressed(original)
      csv, servo, trace = (stage/name/(key+s) for s in (".csv", ".servo.json", ".bin"))
      cmd = dict(c, flags=c["flags"] + ["--trace", str(trace)])
      stdout = ev.stride.old.simulate(build, folder, folder/models[name]["relative_path"], folder/name/"meta.txt",
                                      cmd, csv, servo)
      row = ev.measure(name, c, csv, servo, scenes, {}, stdout, True)
      replay = capture(root, build, models[name], row)  # second C++ run checks CSV, servo and stdout
      check(trace, replay[-1])
      row["trace"], row["trace_sha256"] = f"{name}/{trace.name}", replay[-1]
      row["actions"] = inspect(replay, name, sessions, predictors, gains, c["scene"])
      row["reference"] = {k: ref[k] for k in ("passed", "fall", "stop", "drop", "wall", "pit", "clean_pass", "csv_sha256")}
      return row

    with ThreadPoolExecutor(max_workers=jobs) as pool:
      rows = list(pool.map(trial, [(name, c) for name in sorted(models) for c in CASES]))
    check(folder/"summary.json", digest)
    proof = dict(matrix_sha256=audit.MATRIX, reference_summary_sha256=digest, recipe=RECIPE,
                 hashes={**ev.stride.old.PINNED, **{p.name: sha(p) for p in
                         map(Path, (__file__, noise.__file__, audit.__file__, step_policy.__file__))}},
                 models={k: v["sha256"] for k, v in models.items()}, gains=gains, stats=summarize(rows),
                 replay_matches=len(rows), ticks=sum(r["ticks"] for r in rows))
    dump(stage/"summary.json", dict(**proof, episodes=rows))
    stage.rename(out)
  evidence.parent.mkdir(parents=True, exist_ok=True)
  dump(evidence, dict(**proof, summary_sha256=sha(out/"summary.json")))
  return proof


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  torch.set_num_interop_threads(1)
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_step"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--output-dir", type=Path, default=Path("runs/g1_step/noise"))
  p.add_argument("--evidence", type=Path, default=Path("review/g1-step/noise.json"))
  p.add_argument("--jobs", type=int, default=2, choices=(1, 2))
  args = p.parse_args()
  proof = run(args.root, args.build_dir, args.output_dir, args.evidence, args.jobs)
  for name, stats in proof["stats"].items():
    print(name, stats["all"]["passed"], stats["gap"]["clean_pass"], stats["nongap_actions"])
  print("Native replays", proof["replay_matches"], "physics ticks", proof["ticks"])
