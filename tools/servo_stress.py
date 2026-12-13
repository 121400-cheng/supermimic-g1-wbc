"""Paired, offline C++ servo sensitivity study on every frozen fixed-delay case."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess

from tools import eval_alignment as alignment, eval_ascent, stairs

MATRIX = "e4b4acd0eb9da3fef7674364527ca8826f5fd0f2b3dea977bfea18273aa84d76"
ACTORS = ("control_s1", "timed_s2")
# Fixed hypothetical perturbations, independent of the score and any fit.
PROFILES = {
  "baseline": (0, 0., 0),
  "play": (2, 0., 0),
  "friction": (0, .0025, 0),
  "bandwidth": (0, 0., 4),
  "combined": (2, .0025, 4),
}
sha = stairs.sha


def require(ok, message):
  if not ok:
    raise ValueError(message)


def command_flags(case, profile):
  flags = case["flags"].copy()
  width, loss, tau = PROFILES[profile]
  for key, value in (("--sensor-ms", "8"), ("--actuator-ms", "8"), ("--motor-tau-ms", "0")):
    require(flags.count(key) == 1 and flags[flags.index(key)+1] == value, f"Unexpected {key}")
  flags[flags.index("--motor-tau-ms")+1] = str(tau)
  return flags + ["--play-mrad", str(width), "--passive-friction-fraction", str(loss)]


def check_servo(stats, profile, ticks, stopped):
  width, loss, _ = PROFILES[profile]
  require((stats["half_width_mrad"], stats["passive_fraction"], stats["smoothing_rad_s"]) ==
          (width, loss, .2), "Unexpected stress settings")
  n = ticks * 29
  require(stats["joint_ticks"] == n and stats["bypass"] == 29 * int(stopped), "Wrong joint tick count")
  for field, enabled in (("play_offset", width), ("friction_active", loss)):
    count = stats[field]
    require(0 <= count <= n - stats["bypass"] and bool(count) == bool(enabled), f"Invalid {field}")
  require(0 <= stats["play_held"] <= stats["play_offset"] and
          0 <= stats["peak_offset_rad"] <= width * .001 + 1e-12 and
          0 <= stats["peak_friction_nm"] <= loss * 139 + 1e-12 and
          (stats["dissipation_j"] > 0 if loss else stats["dissipation_j"] == 0), "Implausible servo report")


def aggregate(episodes, cases):
  keys = {(a, c["case"]) for a in ACTORS for c in cases}
  rows = {p: {} for p in PROFILES}
  for r in episodes:
    index = rows[r["profile"]]
    key = r["actor"], r["case"]
    require(key not in index, "Repeated episode")
    index[key] = r
  require(all(set(group) == keys for group in rows.values()), "Unpaired episodes")
  base = rows["baseline"]
  report = {}
  for name, group in rows.items():
    def totals(selected):
      return dict(count=len(selected), **{key: sum(bool(r.get(key)) for r in selected)
                  for key in ("passed", "fall", "stop")})

    def changed(key, gain):
      return [f"{a}/{c}" for (a, c), r in group.items()
              if r[key] == gain and base[a, c][key] != gain]

    counts = {}
    for actor in ACTORS:
      subset = [row for row in group.values() if row["actor"] == actor]
      counts[actor] = {}
      for scene in ("stairs", "flat", "gap"):
        part = [r for r in subset if r["scene"] == scene]
        counts[actor][scene] = totals(part)
        extra = {"stairs": ["both_first", "both_summit"], "gap": ["wall", "pit", "clean_pass"]}
        counts[actor][scene].update({k: sum(r[k] for r in part) for k in extra.get(scene, [])})
    activation = {field: sum(r["servo"][field] for r in group.values())
                  for field in ("joint_ticks", "play_offset", "play_held", "friction_active", "bypass", "dissipation_j")}
    activation.update({field: max(r["servo"][field] for r in group.values())
                       for field in ("peak_offset_rad", "peak_friction_nm")})
    report[name] = dict(**totals(group.values()), by_actor=counts, activation=activation,
                        gained=changed("passed", True), lost=changed("passed", False),
                        new_falls=changed("fall", True), prevented_falls=changed("fall", False))
  return report


def run(build, source, out, destination, jobs, analyze_only=False):
  eval_ascent.check(source / "matrix.json", MATRIX)
  frozen = json.loads((source / "matrix.json").read_bytes())
  original = json.loads((source / "summary.json").read_bytes())
  require(original["complete"] and original["matrix_sha256"] == MATRIX, "Incomplete frozen evaluation")
  protocol = frozen["protocol"]
  for module in (alignment, eval_ascent, stairs, alignment.run_sil, alignment.gap_diagnostics):
    path = Path(module.__file__)
    eval_ascent.check(path, protocol["hashes"][path.name])
  cases = [c for c in protocol["cases"] if c["profile"] == "fixed"]
  require(cases == [c for c in alignment.matrix() if c["profile"] == "fixed"] and len(cases) == 10,
          "Expected all ten fixed 8+8 ms cases")
  inputs = {}
  for key, scene in frozen["scenes"].items():
    inputs[source / f"{key}.mjb"] = scene["sha256"]
  models = {name: source / original["models"][name]["relative_path"] for name in ACTORS}
  for name, model in models.items():
    inputs[model] = original["models"][name]["sha256"]
    inputs[source/name/"meta.txt"] = original["models"][name]["meta_sha256"]
  prior = {(r["actor"], r["case"]): r for r in original["episodes"] if r["actor"] in ACTORS}
  for row in prior.values():
    if row["profile"] in ("fixed", "motor"):
      inputs[source / row["csv"]] = row["csv_sha256"]
  for path, digest in inputs.items():
    eval_ascent.check(path, digest)
  if not analyze_only:
    out.mkdir(parents=True, exist_ok=False)
  binary = build / "g1_cpp_sim"
  files = [binary, build / "libg1_controller.so", Path(__file__), source / "summary.json",
           Path("cpp_deploy/include/servo_stress.hpp"), Path("cpp_deploy/src/mujoco_backend.cpp"),
           Path("cpp_deploy/src/main_cpp_sim.cpp")]
  settings = dict(matrix_sha256=MATRIX, actors=list(ACTORS), cases=[c["case"] for c in cases],
                  models={name: inputs[path] for name, path in models.items()},
                  parameters={p: dict(play_half_mrad=w, friction_fraction=f, motor_tau_ms=t)
                              for p, (w, f, t) in PROFILES.items()},
                  sensor_ms=8, actuator_ms=8, smoothing_rad_s=.2, assumption_only=True,
                  sha256={p.name: sha(p) for p in files})
  if analyze_only:
    plan = json.loads((out / "plan.json").read_bytes())
    # Recompute from the original raw files. Preserve the acquisition program
    # hash even if an analysis-only change was made after that run.
    expected = json.loads(json.dumps(settings))
    expected["sha256"][Path(__file__).name] = plan["sha256"][Path(__file__).name]
    require(plan == expected, "Cannot reuse changed acquisition conditions")
    if (out / "episodes.json").exists():
      previous = json.loads((out / "episodes.json").read_bytes())
      for row in [*previous["episodes"], *previous["faults"].values()]:
        eval_ascent.check(out / row["csv"], row["csv_sha256"])
        eval_ascent.check((out / row["csv"]).with_suffix(".servo.json"), row["servo_sha256"])
  else:
    eval_ascent.dump(out/"plan.json", settings)

  def episode(job, fault=None):
    profile, actor, case = job
    key = case["case"]
    stem = f"{profile}_{actor}_{key}" + (f"_{fault}" if fault else "")
    csv, stats = out / (stem + ".csv"), out / (stem + ".servo.json")
    course = case["course"]
    cmd = [str(x) for x in (binary, source/f"{course}.mjb", models[actor], source/actor/"meta.txt",
                           case["duration_s"], case["speed_cm_s"]/100, 0, 0, .73, csv,
                           *command_flags(case, profile), "--servo-report", stats)]
    if fault:
      cmd.extend([f"--{fault}-ms", "100"])
    if not analyze_only:
      subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
    csv_hash = sha(csv)
    compare = key if profile == "baseline" else key.removesuffix("fixed") + "motor"
    match = None
    if not fault and (profile == "baseline" or (profile == "bandwidth" and (actor, compare) in prior)):
      reference = prior[actor, compare]
      require(csv_hash == reference["csv_sha256"], f"Changed frozen trajectory: {actor}/{compare}")
      match = compare
    score = eval_ascent.score(csv, case, frozen["scenes"][course]["gaps_m"])
    servo = json.loads(stats.read_bytes())
    ticks = csv.read_bytes().count(b"\n") - 1
    check_servo(servo, profile, ticks, score["stop"])
    if fault:
      require(score["stop"] and not score["fall"] and ticks == 81, f"Fault bypass failed: {fault}")
    else:
      timing = alignment.read_timing(csv, alignment.FIXED)
      require(timing["send_ms"]["max"] == timing["sensor_ms"]["max"] == 8 and
              not (timing["dropped"] or timing["rejected"]), "Link delay drift")
    return dict(score, actor=actor, case=key, profile=profile, scene=case["scene"], cli=cmd,
                ticks=ticks, csv=csv.name, csv_sha256=csv_hash, matched_frozen=match, servo=servo,
                servo_sha256=sha(stats))

  rows = []
  with ThreadPoolExecutor(max_workers=jobs) as pool:
    for profile in PROFILES:
      trials = list(pool.map(episode, itertools.product((profile,), ACTORS, cases)))
      rows.extend(trials)
      print(profile, len(trials), "passed", sum(r["passed"] for r in trials), flush=True)
  flat, = [c for c in cases if c["scene"] == "flat"]
  faults = {fault: episode(("combined", ACTORS[0], flat), fault) for fault in ("freeze", "freeze-command")}
  for path, digest in inputs.items():
    eval_ascent.check(path, digest)
  for path in files:
    eval_ascent.check(path, settings["sha256"][path.name])
  matches = {profile: sum(r["matched_frozen"] is not None for r in rows if r["profile"] == profile)
             for profile in ("baseline", "bandwidth")}
  require(matches == dict(baseline=20, bandwidth=12), "Missing reference trajectories")
  summary = aggregate(rows, cases)
  eval_ascent.dump(out / "episodes.json", dict(episodes=rows, faults=faults))
  destination.parent.mkdir(exist_ok=True, parents=True)
  eval_ascent.dump(destination, dict(**settings, frozen_csv_matches=matches, profiles=summary,
                   fault_checks={key: dict(ticks=r["ticks"], stopped=r["stop"], bypass=r["servo"]["bypass"])
                                 for key, r in faults.items()},
                   episodes_sha256=sha(out / "episodes.json"), plan_sha256=sha(out / "plan.json")))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--source", type=Path, default=Path("runs/g1_alignment/eval"))
  p.add_argument("--output-dir", type=Path, default=Path("runs/g1_sysid/stress"))
  p.add_argument("--report", type=Path, default=Path("review/g1-servo-stress.json"))
  p.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3))
  p.add_argument("--analyze-only", action="store_true", help="Recompute the summary from existing native traces")
  args = p.parse_args()
  run(args.build_dir, args.source, args.output_dir, args.report, args.jobs, args.analyze_only)
