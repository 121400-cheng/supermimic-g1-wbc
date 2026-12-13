"""Independently rescore 360 raw timing traces. No simulator or GPU required."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import verify_motor_traces

MATRIX_SHA = "e4b4acd0eb9da3fef7674364527ca8826f5fd0f2b3dea977bfea18273aa84d76"
ARMS = ("baseline", "control", "timed")
PAIRS = ("s1", "s2")
ACTORS = [f"{arm}_{pair}" for pair in PAIRS for arm in ARMS]
AGES = ("sensor", "scan", "action", "send", "applied")


def sha(path):
  with path.open("rb") as f:
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
      h.update(block)
  return h.hexdigest()


def verify(actual, expected, label):
  if isinstance(expected, dict):
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
      raise ValueError(f"{label} keys differ")
    for k in expected:
      verify(actual[k], expected[k], f"{label}.{k}")
  elif isinstance(expected, float):
    if not np.isclose(actual, expected, rtol=0, atol=1e-10):
      raise ValueError(f"{label}: {actual} != {expected}")
  elif actual != expected:
    raise ValueError(f"{label}: {actual} != {expected}")


def ages(data, profile, seed):
  now = np.arange(len(data)) * 2000
  stamps = np.maximum(now - profile["sensor_ms"] * 1000, 0)
  seq, link = verify_motor_traces.verify_transport(data, stamps, profile, seed)
  scan = now % (profile["scan_period_ms"] * 1000)
  if not np.array_equal(scan, data["scan_age_us"]):
    raise ValueError("Changed scan acquisition timestamps")
  result = dict(dropped=link["dropped_packets"], rejected=link["rejected_packets"])
  for name in AGES:
    values = data[name + "_age_us"] / 1000
    if name in ("send", "applied"):
      values = values[seq > 0]
    result[name + "_ms"] = dict(mean=float(values.mean()), p95=float(np.quantile(values, .95)),
                                 max=float(values.max()))
  return result


def sustained(mask):
  """At least 20 consecutive upward-load samples, counted by run boundaries."""
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return bool(np.any(edges[1::2] - edges[::2] >= 20))


def score(data, case, gaps):
  n = len(data)
  ticks = round(case["duration_s"] * 500)
  if (not 0 < n <= ticks or not np.allclose(data["t"], np.arange(1, n + 1) / 500, rtol=0, atol=1e-8)
      or not all(np.isfinite(data[k]).all() for k in data.dtype.names)):
    raise ValueError("Invalid telemetry or 500 Hz clock")
  fall, stop = not bool(data["survived"].all()), bool(data["stop"].any())
  if (n < ticks and not (fall or stop)) or not data["survived"][:-1].all() or data["stop"][:-1].any():
    raise ValueError("Inconsistent early termination")
  drift = float(np.max(np.abs(data["y"])))
  result = dict(fall=fall, stop=stop, max_lateral_m=drift, end_x_m=float(data["x"][-1]))
  intact = n == ticks and not (fall or stop)
  if case["scene"] == "stairs":
    entry = case["approach_cm"] / 100
    top = entry + 5 * (case["tread_cm"] / 100)
    for key, edge, level in (("both_first", entry, 1), ("both_summit", top, 5)):
      result[key] = all(sustained((data[side + "_support_fz"] >= 20)
                         & (data[side + "_support_x"] >= edge + .01)
                         & (data[side + "_sole_z"] >= level * (case["height_cm"] / 100) - .035)
                         & (np.abs(data["y"]) < .9)) for side in ("left", "right"))
    result["passed"] = bool(intact and drift < .9 and result["both_summit"] and data["trailing_ankle_x"][-1] >= top)
  else:
    speed = case["speed_cm_s"] / 100
    avg = float(np.mean(data["vx_heading"][500:])) if n > 500 else None
    passed = (intact and drift <= .25 and abs(avg - speed) <= .15 and
              result["end_x_m"] >= .70 * case["duration_s"] * speed)
    result.update(completed=intact, mean_vx_after_1s=avg, passed=passed)
    if case["scene"] == "gap":
      cleared = bool(intact and np.min(data["trailing_ankle_x"][-500:]) > gaps[-1][-1])
      for surface in ("wall", "pit"):
        result[surface] = any(np.any(data[side + "_" + surface]) for side in ("left", "right"))
      result["passed"] &= cleared
      result.update(both_ankles_past_gap_last_s=cleared,
                    clean_pass=result["passed"] and not result["wall"] and not result["pit"])
  return result


def trial(root, record, case, doc):
  name = record["actor"]
  verify({k: record[k] for k in case}, case, record["case"])
  csv_name = f"{name}/{case['case']}.csv"
  verify(record["csv"], csv_name, "CSV name")
  raw = (root / csv_name).read_bytes()
  verify(hashlib.sha256(raw).hexdigest(), record["csv_sha256"], csv_name)
  stream = io.BytesIO(raw)
  fields = stream.readline().decode().strip().split(",")
  data = np.loadtxt(stream, dtype=[(k, "f8") for k in fields], delimiter=",", ndmin=1)
  metrics = score(data, case, doc["scenes"][case["course"]]["gaps_m"])
  verify({k: record[k] for k in metrics}, metrics, csv_name)
  timing = ages(data, doc["protocol"]["profiles"][case["profile"]], case["seed"])
  verify(record["timing"], timing, csv_name + ".timing")
  out = dict(actor=name, case=case["case"], scene=case["scene"], profile=case["profile"], seed=case["seed"],
             ticks=len(data), dropped=timing["dropped"], rejected=timing["rejected"], **metrics)
  for key in AGES:
    for stat, value in timing[key + "_ms"].items():
      out[f"{key}_{stat}_ms"] = round(value, 6)
  out["csv_sha256"] = record["csv_sha256"]
  return out


def train_timing(config, timing):
  samples = config["iters"] * config["num_envs"] * config["rollout_steps"]
  hist = np.asarray(timing["sample_counts_by_sensor_and_action"])
  if (hist.shape != (7, 11) or hist.dtype.kind not in "iu" or np.any(hist < 0)
      or hist.sum() != samples or timing["policy_samples"] != samples or timing["physics_ticks"] != samples * 10
      or timing["cell_ms"] != 2 or not 0 <= timing["first_step_observation_max_error"] <= 2e-5):
    raise ValueError("Invalid training delay histogram")
  means = {}
  for key, counts in (("sensor", hist.sum(axis=1)), ("action", hist.sum(axis=0))):
    delays = 2 * np.arange(len(counts))
    if not set(delays[counts > 0]) <= set(config[f"{key}_delay_ms"]):
      raise ValueError("Delay outside configured range")
    means[key + "_mean_ms"] = float(delays @ counts / samples)
  return dict(**means, total_mean_ms=sum(means.values()), **timing)


def strata(cases):
  groups = {}
  for c in cases:
    scene = c["scene"]
    names = [scene]
    if scene == "stairs":
      names.append(f"stairs_{c['height_cm']}cm")
    for name in names:
      for key in (name, name + "_" + c["profile"]):
        groups.setdefault(key, []).append(c["case"])
  return groups


def counts(rows, group):
  metrics = ["passed", "fall", "stop"]
  if group.startswith("stairs"):
    metrics += ["both_first", "both_summit"]
  if group.startswith("gap"):
    metrics += ["clean_pass", "wall", "pit"]
  drift = [r["max_lateral_m"] for r in rows]
  return dict(count=len(rows), mean_max_lateral_m=sum(drift)/len(rows), worst_lateral_m=max(drift),
              **{k: sum(r[k] for r in rows) for k in metrics})


def compare(lookup, groups, raw):
  arms, seeds, pairs = {}, {}, {}
  for group, ids in groups.items():
    for arm in ARMS:
      rows = []
      for seed in PAIRS:
        actor = arm + "_" + seed
        sample = [lookup[actor, i] for i in ids]
        stats = counts(sample, group)
        verify(raw["stats"][actor][group], stats, f"{actor}.{group}")
        rows.extend(sample)
        if group in ("stairs", "stairs_5cm", "stairs_8cm", "flat", "gap"):
          seeds.setdefault(actor, {})[group] = stats
      arms.setdefault(arm, {})[group] = counts(rows, group)
    for seed in PAIRS:
      for after, before in (("control", "baseline"), ("timed", "baseline"), ("timed", "control")):
        a, b = after + "_" + seed, before + "_" + seed
        name = f"{a}_vs_{b}"
        metrics = set(stats) - {"count", "mean_max_lateral_m", "worst_lateral_m"}
        if set(raw["paired"][name][group]) != metrics:
          raise ValueError(f"Missing paired metrics in {name}.{group}")
        for key in sorted(metrics):
          saved = raw["paired"][name][group][key]
          changes = {"gained": [i for i in ids if lookup[a, i][key] and not lookup[b, i][key]],
                     "lost": [i for i in ids if lookup[b, i][key] and not lookup[a, i][key]]}
          verify(saved, changes, f"{name}.{group}.{key}")
          if key == "passed" and group in ("stairs", "stairs_5cm", "stairs_8cm", "flat", "gap"):
            won, lost = len(changes["gained"]), len(changes["lost"])
            pairs.setdefault(name, {})[group] = dict(count=len(ids), gained=won, lost=lost, delta=won-lost)
  return dict(by_arm=arms, by_seed=seeds, paired_passes=pairs)


def audit(root, build=None):
  folder = root / "eval"
  verify(sha(folder / "matrix.json"), MATRIX_SHA, "Frozen matrix")
  doc = json.loads((folder / "matrix.json").read_bytes())
  report = json.loads((folder / "summary.json").read_bytes())
  if not report["complete"] or report["matrix_sha256"] != MATRIX_SHA or set(report["models"]) != set(ACTORS):
    raise ValueError("Incomplete evaluation")
  cases = doc["protocol"]["cases"]
  for name, item in doc["scenes"].items():
    verify(sha(folder / (name + ".mjb")), item["sha256"], name)
  for name, digest in doc["protocol"]["hashes"].items():
    if name.endswith(".py"):
      src = Path(__file__).resolve().parents[1] / ("cpp_deploy" if name in ("run_sil.py", "gap_diagnostics.py") else "tools")
      verify(sha(src / name), digest, name)
    elif build is not None:
      verify(sha(build / name), digest, name)
  summary = dict(matrix_sha256=MATRIX_SHA, raw_summary_sha256=sha(folder / "summary.json"),
                 transport_verifier_sha256=sha(Path(verify_motor_traces.__file__)),
                 audit_sha256=sha(Path(__file__)), models={}, training={}, hashes=doc["protocol"]["hashes"])
  for actor in ACTORS:
    model = report["models"][actor]
    verify(sha(folder / model["relative_path"]), model["sha256"], actor)
    verify(sha(folder / actor / "meta.txt"), model["meta_sha256"], actor + ".meta")
    summary["models"][actor] = {k: model[k] for k in ("sha256", "meta_sha256")}
    if not actor.startswith("baseline"):
      train = root / "train" / actor
      cfg = json.loads((train / "training_scan.json").read_bytes())
      verify(cfg["transport"], "step" if actor.startswith("control") else "tick", actor)
      verify((cfg["iters"], cfg["num_envs"], cfg["rollout_steps"], cfg["seed"]),
             (64, 128, 24, 4613 if actor.endswith("s1") else 7481), actor)
      manifest = json.loads((root / "models" / actor / "manifest.json").read_bytes())["models"]["perceptive"]
      verify(manifest["sha256"], model["sha256"], actor + ".export")
      verify(sha(train / "actor_perceptive.pt"), manifest["checkpoint_sha256"], actor + ".actor")
      t = train_timing(cfg, json.loads((train / "timing.json").read_bytes()))
      t.update(seed=cfg["seed"], transport=cfg["transport"], actor_sha256=manifest["checkpoint_sha256"])
      t["hashes"] = {k: sha(train / k) for k in ("timing.json", "training_scan.json", "updates.jsonl", "trainer.pt")}
      summary["training"][actor] = t
  index = {(r["actor"], r["case"]): r for r in report["episodes"]}
  if len(index) != len(report["episodes"]) or set(index) != {(a, c["case"]) for a in ACTORS for c in cases}:
    raise ValueError("Missing or duplicate raw episode")
  checked = {(a, c["case"]): trial(folder, index[a, c["case"]], c, doc) for a in ACTORS for c in cases}
  summary.update(compare(checked, strata(cases), report))
  summary.update(episodes=len(checked), ticks=sum(r["ticks"] for r in checked.values()))
  return list(checked.values()), summary


def publish(rows, summary, out, check=False):
  out.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=out.parent) as temp:
    stage = Path(temp) / "audit"
    stage.mkdir()
    scores = stage / "scores.csv"
    with scores.open("x", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
      writer.writeheader()
      writer.writerows(rows)
    summary["scores_sha256"] = sha(scores)
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8", newline="\n")
    if check or out.exists():
      for path in stage.iterdir():
        verify(sha(out / path.name), sha(path), path.name)
    else:
      stage.rename(out)
  print("Verified", len(rows), "traces", summary["ticks"], "ticks", summary["scores_sha256"])


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_alignment"))
  p.add_argument("--build-dir", type=Path)
  p.add_argument("--output-dir", type=Path, default=Path("review/g1-alignment"))
  p.add_argument("--check", action="store_true")
  args = p.parse_args()
  publish(*audit(args.root, args.build_dir), args.output_dir, args.check)
