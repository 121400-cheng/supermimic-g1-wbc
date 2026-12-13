"""CPU wall-clock audit for the frozen 997-input flat profiles. No hardware I/O."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

ACTOR = "ascent_s1_long"
SOURCE = Path("cpp_deploy/tests/host_timing.cpp")


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
  if not condition:
    raise ValueError(message)


def table(path):
  with path.open() as f:
    return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def distribution(values):
  """Nearest-rank percentiles, all values in microseconds. No warmup removal."""
  xs = sorted(values)
  if not xs:
    return {"n": 0}
  check(xs[0] >= 0 and all(math.isfinite(x) for x in xs), "Bad time measurement")
  result = {"n": len(xs), "max": xs[-1]}
  for p in (50, 95, 99):
    result[f"p{p}"] = xs[math.ceil(p * len(xs) / 100) - 1]
  for limit in (2000, 20000, 60000):
    result[f"gt_{limit}"] = sum(x > limit for x in xs)
  return result


def transitions(rows, key):
  """Return only first observations of nonzero, non-damping command sequences."""
  result = {}
  last = 0
  for k, row in enumerate(rows):
    if row["stop"]:
      continue
    value = int(row[key])
    check(value >= last and row[key] == value, "Invalid sequence")
    if value > last:
      result[value] = k
      last = value
  return result


def validate_ticks(rows):
  check(0 < len(rows) <= 3000, "Invalid duration")
  for i, t in enumerate(rows):
    check(all(math.isfinite(v) for v in t.values()), "Non-finite telemetry")
    check(i == len(rows) - 1 or (not t["stop"] and t["survived"]), "Continued after termination")
    if "k" in t:
      check(t["k"] == i and t["sample_us"] <= t["now_us"] <= t["rx_us"] <= t["write_us"] <= t["finish_us"],
            "Non-causal host clocks")
    else:
      check(abs(t["t"] - (i+1)/500) < 1e-8, "Missing native ticks")
  check(len(rows) == 3000 or rows[-1]["stop"] or not rows[-1]["survived"], "Unexpected early exit")


def native_summary(runs):
  first, held, late = [], [], []
  episodes = []
  for rows in runs:
    validate_ticks(rows)
    edges = transitions(rows, "applied_seq")
    first.extend(rows[i]["applied_age_us"] for i in edges.values())
    held.extend(r["applied_age_us"] for r in rows if r["applied_seq"] and not r["stop"])
    late.extend(r["late_us"] for r in rows)
    episodes.append(dict(ticks=len(rows), first_tick=next(iter(edges.values()), None), unique_actions=len(edges),
                         fall=not rows[-1]["survived"], stop=bool(rows[-1]["stop"])))
  return dict(episodes=episodes, wake_late=distribution(late), source_to_first_rx=distribution(first),
              age_at_rx_including_held=distribution(held))


def probe_summary(runs):
  idle, concurrent, wake, age, held, post, service, issue_delay = ([] for _ in range(8))
  periods, adoption = Counter(), Counter()
  episodes = []
  for rows, calls in runs:
    validate_ticks(rows)
    check(all(c["seq"] == i+1 and c["returned_us"] >= c["enter_us"]
              for i, c in enumerate(calls)), "Invalid inference clock or id")
    idle.extend(c["idle_ort_us"] for c in calls)
    concurrent.extend(c["ort_us"] for c in calls)
    wake.extend(t["late_us"] for t in rows)
    service.extend(t["finish_us"] - t["now_us"] for t in rows)
    held.extend(t["write_us"] - t["source_us"] for t in rows if t["applied_seq"] and not t["stop"])
    issued = transitions(rows, "policy_seq")
    applied = transitions(rows, "applied_seq")
    # Map report source stamps to the actual 50 Hz sample, not to seq*10.
    # The latest-value mailbox may skip observations under scheduling stalls.
    samples = {r["sample_us"]: k for k, r in enumerate(rows) if k % 10 == 0}
    for seq, k in applied.items():
      t = rows[k]
      check(seq in issued and seq <= len(calls) and t["source_us"] in samples, "Unmatched inference")
      origin = samples[t["source_us"]]
      call = calls[seq-1]
      check(origin < issued[seq] <= k and rows[origin]["now_us"] <= call["enter_us"] <=
            call["returned_us"] <= rows[issued[seq]]["rx_us"] <= t["write_us"], "Non-causal command")
      periods[k - origin] += 1
      adoption[issued[seq] - origin] += 1
      age.append(t["write_us"] - t["source_us"])
      post.append(t["write_us"] - call["returned_us"])
      issue_delay.append(call["enter_us"] - rows[origin]["now_us"])
    episodes.append(dict(ticks=len(rows), calls=len(calls), control_updates=len(issued),
                         unique_applied=len(applied), unapplied_calls=len(calls)-len(applied),
                         first_tick=next(iter(applied.values()), None), fall=not rows[-1]["survived"],
                         stop=bool(rows[-1]["stop"])))
  return dict(episodes=episodes, ort_idle_50hz=distribution(idle), ort_with_physics=distribution(concurrent),
              wake_late=distribution(wake), tick_work=distribution(service),
              policy_tick_to_ort_entry=distribution(issue_delay), ort_return_to_first_write=distribution(post),
              source_to_first_write=distribution(age), age_at_write_including_held=distribution(held),
              ticks_to_adoption=dict(sorted(adoption.items())), ticks_to_motor_write=dict(sorted(periods.items())))


def virtual_parity(rows, native):
  validate_ticks(rows)
  validate_ticks(native)
  check(len(rows) == len(native), "Virtual horizon changed")
  worst = 0
  for t, ref in zip(rows, native):
    for key in ("policy_seq", "applied_seq", "stop", "survived"):
      check(t[key] == ref[key], "Virtual command timing changed")
    check(t["now_us"] - t["sample_us"] == ref["sensor_age_us"] and
          t["now_us"] - t["scan_us"] == ref["scan_age_us"], "Observation age changed")
    if t["applied_seq"]:
      check(t["rx_us"] - t["source_us"] == ref["applied_age_us"], "Application age changed")
    worst = max(worst, abs(ref["x"] - t["x"]), abs(ref["y"] - t["y"]))
  check(worst < 1e-8, "Observer changed virtual trajectory")
  return worst


def stall_summary(ticks, calls):
  validate_ticks(ticks)
  check(len(calls) >= 6 and calls[5]["returned_us"] - calls[5]["enter_us"] >= 75000, "Stall not injected")
  last = ticks[-1]
  check(last["stop"] and last["survived"] and last["policy_seq"] == 5, "Expected damping before action 6")
  # The control thread samples its watchdog clock *inside* step_500hz. The
  # tick start is a lower bound. rx_us after the call is an upper bound.
  source = ticks[-2]["source_us"]
  check(last["rx_us"] - source > 60_000 and last["write_us"] < calls[5]["returned_us"],
        "Expected stale action before the stalled inference returned")
  return dict(injected_wait_us=75000, inference_seq=6, stop_tick=int(last["k"]),
              age_of_action_5_before_step_us=last["now_us"] - source,
              age_of_action_5_after_step_us=last["rx_us"] - source,
              stall_elapsed_at_stop_us=last["write_us"] - calls[5]["enter_us"], damping_verified=True)


def summarize(out):
  data = json.loads((out / "manifest.json").read_text())
  for name, sha in data["raw"].items():
    check(digest(out / name) == sha, f"Raw data changed: {name}")
  results = {}
  for profile in ("clean", "delay"):
    def trace(prefix, kind):
      return table(out / f"{profile}.{prefix}.{kind}.csv")
    native = trace("virtual", "native")
    repeats = range(data["repeats"])
    profile_stats = dict(
      virtual_native=native_summary([native]),
      virtual_max_xy_error_m=virtual_parity(trace("virtual", "ticks"), native),
      async_native=native_summary([trace(i, "native") for i in repeats]),
      async_observer=probe_summary([(trace(i, "ticks"), trace(i, "calls")) for i in repeats]))
    results[profile] = profile_stats
  return dict(schema=1, units="microseconds unless noted", scope="WSL host scheduling, no hardware",
              analysis_script_sha256=digest(Path(__file__)),
              manifest_sha256=digest(out / "manifest.json"), provenance=data["provenance"],
              profiles=results, synthetic_fault=stall_summary(table(out / "stall.ticks.csv"),
                                                             table(out / "stall.calls.csv")))


def measure(args):
  out, build, root = args.output_dir, args.build_dir.resolve(), args.root
  cpus = set(args.cpus)
  check(len(cpus) == 2 and cpus <= os.sched_getaffinity(0), "Choose two available logical CPUs")
  os.sched_setaffinity(0, cpus)
  os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
  test = root / "test"
  summary = json.loads((test / "summary.json").read_bytes())
  matrix = json.loads((test / "matrix.json").read_bytes())
  scene = test / "flat.mjb"
  meta = test / ACTOR / "meta.txt"
  model = root / "models" / ACTOR / "perceptive.onnx"
  binary = build / "g1_cpp_sim"
  lib = build / "libg1_controller.so"
  backend = build / "CMakeFiles/g1_cpp_sim.dir/src/mujoco_backend.cpp.o"
  mujoco = Path(find_spec("mujoco").origin).resolve().parent
  mjlib, = mujoco.glob("libmujoco.so.*")
  check(summary["complete"] and digest(test / "matrix.json") == summary["matrix_sha256"] and
        digest(scene) == matrix["scenes"]["flat"]["sha256"] and
        digest(model) == summary["models"][ACTOR]["sha256"] and
        digest(meta) == summary["models"][ACTOR]["meta_sha256"], "Frozen evidence changed")
  for path in (binary, lib):
    check(digest(path) == matrix["protocol"]["hashes"][path.name], f"Changed build: {path}")
  paths = [model, scene, meta, binary, lib, backend, mjlib, build / "libonnxruntime.so.1", SOURCE, Path(__file__)]
  provenance = dict(actor=ACTOR, cpus=sorted(cpus), kernel=platform.release(), matrix_sha256=summary["matrix_sha256"],
                    cpu=next(s.split(":")[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                             if s.startswith("model name")), hashes={p.name: digest(p) for p in paths})
  out.mkdir(parents=True, exist_ok=False)
  with tempfile.TemporaryDirectory() as tmp:
    probe = Path(tmp) / "observer"
    subprocess.run(["g++", "-std=c++20", "-O3", "-DNDEBUG", "-ffp-contract=off", "-pthread",
                    "-Wall", "-Wextra", "-Wpedantic", "-Icpp_deploy/include", "-I", mujoco / "include",
                    SOURCE, backend, "-L", build, "-lg1_controller", mjlib,
                    f"-Wl,-rpath,{build}:{mujoco}", "-o", probe], check=True)
    provenance["hashes"]["observer"] = digest(probe)

    def instrument(prefix, profile, mode):
      p = subprocess.run([probe, out / prefix, scene, model, meta, profile, mode],
                         check=True, text=True, stdout=subprocess.PIPE, timeout=40)
      ort, mj, reason = p.stdout.split()
      provenance.update(ort=ort, mujoco=mj)
      print(prefix, reason, flush=True)

    for profile in ("clean", "delay"):
      row, = [r for r in summary["episodes"] if r["actor"] == ACTOR and r["case"] == f"flat_{profile}_72031"]
      args0 = [binary, scene, model, meta, "6", "0.75", "0", "0", "0.73"]
      for index in ["virtual", *range(args.repeats)]:
        label = f"{profile}.{index}"
        csv_path = out / (label + ".native.csv")
        flags = [] if index == "virtual" else ["--async"]
        subprocess.run([*args0, csv_path, *row["flags"], *flags], check=True, timeout=30)
        if not flags:
          check(digest(csv_path) == row["csv_sha256"], "Native virtual CSV no longer matches frozen model")
        instrument(label, profile, "async" if flags else "virtual")
    instrument("stall", "clean", "stall")
  raw = {p.name: digest(p) for p in sorted(out.glob("*.csv"))}
  manifest = dict(provenance=provenance, repeats=args.repeats, raw=raw)
  (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_showcase_build"))
  parser.add_argument("--root", type=Path, default=Path("runs/g1_ascent"))
  parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_alignment/host"))
  parser.add_argument("--report", type=Path, default=Path("review/g1-host-timing.json"))
  parser.add_argument("--cpus", type=int, nargs=2, default=[12, 14])
  parser.add_argument("--repeats", type=int, choices=range(1, 11), default=2)
  parser.add_argument("--summarize-only", action="store_true")
  opts = parser.parse_args()
  if not opts.summarize_only:
    measure(opts)
  results = summarize(opts.output_dir)
  opts.report.parent.mkdir(exist_ok=True, parents=True)
  opts.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
  print(opts.report)
