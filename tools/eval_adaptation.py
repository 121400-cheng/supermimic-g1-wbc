"""Frozen offline adaptation study. Run sequential batches with --model NAME=PATH."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import eval_alignment as align, eval_ascent, replay_waits, servo_stress, stairs
from tools.eval_ascent import check, dump
from tools.servo_stress import require
from tools.stairs import sha

WAITS = Path("review/g1-waits/delay.txt")
PINNED = {
  "g1_cpp_sim": "1ab5d0d7a6c35e54441ab2bc8c2eb35d2b685e5b4ce96fff5544cdcaec007732",
  "libg1_controller.so": "caa4c2cedc1358d0a84f0cad8fb25003bc99ee4a18b5f978568f446281f9c37f",
  "delay.txt": "28ceae9ccf2f49b4708535a54d1f7b147e3a3a1d60fd9ef653898667a6207702",
}
MAIN = ("clean", "fixed", "play", "combined")
ACTIVE = {"play": "play", "combined": "combined"}


def matrix():
  cases = []

  def add(scene, course, v, seconds, seed, probe, **geometry):
    for profile in (*MAIN, "wait") if probe else MAIN:
      link = align.PROFILES["clean"] if profile == "clean" else align.FIXED
      flags = link.flags(seed)
      if profile in ACTIVE:
        flags = servo_stress.command_flags(dict(flags=flags), ACTIVE[profile])
      if profile == "wait":
        flags += ["--policy-waits", str(WAITS)]
      if scene != "stairs":
        flags += ["--feedback", "--masked-scan"]
      cases.append(dict(case=f"{course}_v{v}_{profile}", scene=scene, course=course, speed_cm_s=v,
                        duration_s=seconds, profile=profile, seed=seed, flags=flags, **geometry))

  for i, (h, x, v) in enumerate(itertools.product((5, 8), (89, 121), (49, 61))):
    duration = math.ceil(10 * (x + stairs.RISERS * 32 + 90) / v + 5) / 10
    add("stairs", f"h{h}_x{x}_w32", v, duration, 91401+i, (x, v) == (89, 61),
        height_cm=h, approach_cm=x, tread_cm=32)
  add("flat", "flat", 75, 6, 91411, True)
  for i, (width, offset) in enumerate(((215, 105), (245, -55), (270, 35))):
    add("gap", f"gap{width}_offset{offset}", 80, 7, 91412+i, i == 1, width_mm=width, offset_mm=offset)
  return cases


def freeze(build, out):
  import mujoco
  import onnxruntime as ort

  for key, digest in PINNED.items():
    check(WAITS if key == WAITS.name else build/key, digest)
  scripts = [Path(__file__), *(Path(m.__file__) for m in
             (align, eval_ascent, stairs, replay_waits, servo_stress, align.run_sil, align.gap_diagnostics))]
  cases = matrix()
  protocol = dict(schema=1, physics_hz=500, policy_hz=50, pelvis_m=.73, mujoco=mujoco.__version__,
                  ort=ort.__version__, hashes={**PINNED, **{p.name: sha(p) for p in scripts}},
                  cases=cases, primary=list(MAIN), supplementary=["wait"])
  courses = {c["course"]: c for c in cases}
  manifest = out / "matrix.json"
  if manifest.exists():
    doc = json.loads(manifest.read_bytes())
    require(doc["protocol"] == protocol and doc["scenes"].keys() == courses.keys(), "Changed protocol")
    for course, info in doc["scenes"].items():
      check(out / f"{course}.mjb", info["sha256"])
    return doc

  from mujoco_deploy_utils import build_deploy_scene
  require(not any(out.iterdir()), "Use an empty eval directory")
  scenes = {}
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    for key, case in courses.items():
      path = Path(tmp) / f"{key}.mjb"
      gaps = []
      if case["scene"] == "stairs":
        stairs.make_scene(path, case["approach_cm"]/100, case["tread_cm"]/100, case["height_cm"]/100)
      else:
        if case["scene"] == "gap":
          model = build_deploy_scene("gap_28cm", case["width_mm"]/1000, gap_offset=case["offset_mm"]/1000)
          gaps = align.gaps_from_model(model)
        else:
          model = build_deploy_scene("flat")
        mujoco.mj_saveModel(model, str(path), None)
      scenes[key] = dict(sha256=sha(path), gaps_m=gaps)
    for path in Path(tmp).glob("*.mjb"):
      path.rename(out/path.name)
  doc = dict(protocol=protocol, scenes=scenes)
  dump(manifest, doc)
  return doc


def timing(csv, profile, offsets):
  link = align.PROFILES["clean"] if profile == "clean" else align.FIXED
  offsets = offsets if profile == "wait" else np.zeros(600, dtype=int)
  fields = ("policy_seq", "applied_seq", "sensor_age_us", "scan_age_us", "action_age_us",
            "applied_age_us", "packet_seq", "send_age_us", "dropped", "rejected", "rx_fault",
            "stop", "survived", "fail_drop", "fail_tilt", "fail_height")
  with csv.open() as f:
    names = next(f).strip().split(",")
    rows = np.loadtxt(f, delimiter=",", ndmin=2, usecols=[names.index(k) for k in fields])
  data = dict(zip(fields, rows.T))
  require(np.isfinite(rows).all() and not any(data[k].any() for k in ("dropped", "rejected", "rx_fault")),
          "Unexpected transport or telemetry fault")
  valid = data["stop"] == 0
  failed = np.logical_or.reduce([data[k] for k in align.gap_diagnostics.FAIL_FLAGS])
  require(np.array_equal(failed, data["survived"] == 0) and not (failed | ~valid)[:-1].any(),
          "Inconsistent termination")
  for key, expected in replay_waits.timeline(len(rows), link, offsets).items():
    require(np.array_equal(data[key][valid], expected[valid]), f"Unexpected {key}")
  ages = data["applied_age_us"][valid & (data["applied_seq"] > 0)] / 1000
  return dict(ticks=len(rows), drop=bool(data["fail_drop"].any()),
              timing=dict(first_effect_tick=next(iter(np.flatnonzero(data["applied_seq"] > 0).tolist()), None),
                          applied_ms=dict(p95=float(np.percentile(ages, 95)), max=float(ages.max())) if len(ages) else None))


def groups(c):
  profile, scene = c["profile"], c["scene"]
  yield profile
  yield f"{scene}_{profile}"
  if profile != "wait":
    yield "main"
    yield scene
    if scene == "stairs":
      yield f"stairs_{c['height_cm']}cm"
      yield f"stairs_{c['height_cm']}cm_{profile}"


def aggregate(rows, cases):
  by_actor, strata = {}, {}
  for c in cases:
    for name in groups(c):
      strata.setdefault(name, []).append(c["case"])
  for r in rows:
    index = by_actor.setdefault(r["actor"], {})
    require(r["case"] not in index, "Duplicate case")
    index[r["case"]] = r
  expected = {c["case"] for c in cases}
  require(len(expected) == len(cases) and by_actor and all(set(v) == expected for v in by_actor.values()),
          "Incomplete evaluation")
  stats, paired = {}, {}
  for name, actor in by_actor.items():
    stats[name] = {}
    for group, ids in strata.items():
      part = [actor[i] for i in ids]
      fields = ["passed", "fall", "stop", "drop"]
      if group.startswith("stairs"):
        fields += ["both_first", "both_summit"]
      if group.startswith("gap"):
        fields += ["clean_pass", "wall", "pit", "no_contact"]
      lateral = [r["max_lateral_m"] for r in part]
      activation = {k: sum(r["servo"][k] for r in part)
                    for k in ("joint_ticks", "play_offset", "play_held", "friction_active", "bypass", "dissipation_j")}
      stats[name][group] = dict(count=len(part), mean_max_lateral_m=sum(lateral)/len(part),
                                worst_lateral_m=max(lateral), activation=activation,
                                **{k: sum(r[k] for r in part) for k in fields})
      for prefix in ("base_", "control_"):
        ref = prefix + name.rsplit("_", 1)[-1]
        if ref in by_actor and ref != name and not name.startswith("base_"):
          paired.setdefault(f"{name}_vs_{ref}", {})[group] = {
            k: dict(gained=[i for i in ids if actor[i][k] and not by_actor[ref][i][k]],
                    lost=[i for i in ids if not actor[i][k] and by_actor[ref][i][k]]) for k in fields}
  return stats, paired


def run(build, out, models, jobs):
  out.mkdir(exist_ok=True, parents=True)
  doc = freeze(build, out)
  cases = doc["protocol"]["cases"]
  offsets = np.loadtxt(WAITS, dtype=int).ravel()
  require(len(offsets) == 600 and (offsets >= 1).all() and (offsets <= 9).all(), "Invalid wait offsets")
  digest = sha(out/"matrix.json")
  dest = out/"summary.json"
  report = dict(complete=False, matrix_sha256=digest, models={}, episodes=[])
  if dest.exists():
    report = json.loads(dest.read_bytes())
    require(report["complete"] and report["matrix_sha256"] == digest and
            set(report["models"]) == {r["actor"] for r in report["episodes"]}, "Invalid prior report")
    for name, info in report["models"].items():
      check(out/info["relative_path"], info["sha256"])
      check(out/name/"meta.txt", info["meta_sha256"])
    for r in report["episodes"]:
      check(out/r["csv"], r["csv_sha256"])
      check(out/r["servo_file"], r["servo_sha256"])
    require(aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Changed statistics")
  for name, model in models.items():
    if name in report["models"]:
      check(model, report["models"][name]["sha256"])
      continue
    require(not (out/name).exists(), f"Untracked output: {name}")
    before = sha(model)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
      folder = Path(tmp)/name
      folder.mkdir()
      meta = folder/"meta.txt"
      meta.write_bytes(eval_ascent.metadata(model))
      meta_hash = sha(meta)
      require(all(m["meta_sha256"] == meta_hash for m in report["models"].values()), "Control metadata changed")

      def episode(c):
        csv = folder/(c["case"]+".csv")
        servo = folder/(c["case"]+".servo.json")
        cmd = [build/"g1_cpp_sim", out/(c["course"]+".mjb"), model, meta, str(c["duration_s"]),
               str(c["speed_cm_s"]/100), "0", "0", "0.73", csv, *c["flags"], "--servo-report", servo]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode:
          raise RuntimeError(f"{name}/{c['case']}: {proc.stderr}")
        score = eval_ascent.score(csv, c, doc["scenes"][c["course"]]["gaps_m"])
        clocks = timing(csv, c["profile"], offsets)
        stats = json.loads(servo.read_bytes())
        servo_stress.check_servo(stats, ACTIVE.get(c["profile"], "baseline"), clocks["ticks"], score["stop"])
        return {**c, **score, **clocks, "actor": name, "cpp": proc.stdout.strip(), "servo": stats,
                "csv": f"{name}/{csv.name}", "csv_sha256": sha(csv),
                "servo_file": f"{name}/{servo.name}", "servo_sha256": sha(servo)}

      with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(episode, cases))
      check(model, before)
      check(meta, meta_hash)
      check(out/"matrix.json", digest)
      check(WAITS, PINNED[WAITS.name])
      report["models"][name] = dict(path=str(model), relative_path=os.path.relpath(model, out),
                                    sha256=before, meta_sha256=meta_hash)
      report["episodes"].extend(rows)
      report["stats"], report["paired"] = aggregate(report["episodes"], cases)
      report["complete"] = True
      folder.rename(out/name)
      dump(dest, report)
      print(name, {k: report["stats"][name][k]["passed"] for k in ("main", "stairs", "flat", "gap", "wait")},
            flush=True)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--output-dir", type=Path, default=Path("runs/g1_adaptation/eval"))
  p.add_argument("--model", required=True, action="append")
  p.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3))
  args = p.parse_args()
  run(args.build_dir, args.output_dir, align.parse_models(args.model), args.jobs)
