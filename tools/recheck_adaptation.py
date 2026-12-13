"""Read-only verification of the frozen adaptation trials. Optional native regeneration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import eval_adaptation as evaluation
from tools.eval_ascent import check, metadata, score
from tools.servo_stress import check_servo, require

MATRIX = "c69dbc89e659a9d832a3c3fa2212b1c3bd867c8961cd057e85a8a7f950dda49a"
ACTORS = {f"{kind}_s{seed}" for seed in (1, 2) for kind in ("base", "control", "robust")}


def check_order(rows, actors, cases):
  expected = {(name, c["case"]) for name in actors for c in cases}
  actual = [(r["actor"], r["case"]) for r in rows]
  require(len(actual) == len(expected) and set(actual) == expected, "Missing, unknown or duplicate trial")


def clocks(path, profile, waits):
  """Construct 500 Hz release events and shift by the fixed FIFO. No timeline helper."""
  fields = ("t", "policy_seq", "applied_seq", "packet_seq", "sensor_age_us", "send_age_us",
            "action_age_us", "applied_age_us", "scan_age_us", "stop", "rx_fault", "dropped", "rejected",
            "survived", "fail_drop", "fail_height", "fail_tilt")
  with path.open() as f:
    keys = next(f).strip().split(",")
    data = np.loadtxt(f, delimiter=",", ndmin=2, usecols=[keys.index(k) for k in fields])
  d = dict(zip(fields, data.T))
  n = len(data)
  k = np.arange(n)
  require(n and np.isfinite(data).all() and np.allclose(d["t"], (k+1)/500, rtol=0, atol=1e-8),
          "Invalid 500 Hz log")
  for key in fields[9:]:
    require(np.isin(d[key], [0, 1]).all(), f"Invalid flag {key}")
  failed = (d["fail_drop"] + d["fail_height"] + d["fail_tilt"]) > 0
  require(np.array_equal(failed, d["survived"] == 0) and
          not (failed | (d["stop"] == 1))[:-1].any(), "Inconsistent terminal event")
  require(not (d["rx_fault"] + d["dropped"] + d["rejected"]).any(), "Unexpected transport fault")
  lag = 0 if profile == "clean" else 4
  sample = np.arange(0, n, 10)
  release = sample + (waits[:len(sample)] if profile == "wait" else 0)
  seq = np.zeros(n, dtype=int)
  seq[release[release < n]] = 1
  seq = np.cumsum(seq)
  received = np.pad(seq, (lag, 0))[:n]

  def age(index):
    return np.where(index == 0, 0, (k - np.maximum(0, (index-1)*10 - lag))*2000)

  valid = d["stop"] == 0
  expected = dict(policy_seq=seq, applied_seq=received, packet_seq=np.maximum(k+1-lag, 0),
                  send_age_us=np.minimum(k, lag)*2000, sensor_age_us=np.minimum(k, lag)*2000,
                  action_age_us=age(seq), applied_age_us=age(received), scan_age_us=k % 10 * 2000)
  for key, value in expected.items():
    require(np.array_equal(d[key][valid], value[valid]), f"Changed {key} in {path.name}")
  times = age(received)[valid & (received > 0)] / 1000
  active = np.flatnonzero(d["applied_seq"] > 0)
  return dict(ticks=n, drop=bool(d["fail_drop"].any()),
              timing=dict(first_effect_tick=int(active[0]) if len(active) else None,
                          applied_ms=dict(p95=float(np.percentile(times, 95)), max=float(times.max()))
                          if len(times) else None))


def recheck(root, build, jobs, rerun, full):
  check(root/"matrix.json", MATRIX)
  doc = json.loads((root/"matrix.json").read_bytes())
  protocol = doc["protocol"]
  cases = evaluation.matrix()
  require(cases == protocol["cases"], "Changed trial design")
  for name, digest in protocol["hashes"].items():
    if name.endswith(".py"):
      path = Path("cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools") / name
    elif name == "delay.txt":
      path = evaluation.WAITS
    elif rerun:
      path = build / name
    else:
      continue
    check(path, digest)
  for name, scene in doc["scenes"].items():
    check(root/f"{name}.mjb", scene["sha256"])
  waits = np.loadtxt(evaluation.WAITS, dtype=int).ravel()
  report = (root/"summary.json").read_bytes()
  result = json.loads(report)
  models = result["models"]
  require(result["complete"] and result["matrix_sha256"] == MATRIX and models, "Incomplete evaluation")
  require(set(models) <= ACTORS and (not full or set(models) == ACTORS), "Unexpected set of models")
  check_order(result["episodes"], models, cases)
  require(len({m["meta_sha256"] for m in models.values()}) == 1, "Control settings differ")
  for name, record in models.items():
    model = root/record["relative_path"]
    check(model, record["sha256"])
    check(root/name/"meta.txt", record["meta_sha256"])
    require(metadata(model) == (root/name/"meta.txt").read_bytes(), "Metadata differs from ONNX")
  indexed = {c["case"]: c for c in cases}

  def one(row):
    name = row["actor"]
    c = indexed[row["case"]]
    key = f"{name}/{c['case']}"
    csv, servo = root/(key+".csv"), root/(key+".servo.json")
    require(row["csv"] == key+".csv" and row["servo_file"] == key+".servo.json", f"Path mismatch: {key}")
    check(csv, row["csv_sha256"])
    check(servo, row["servo_sha256"])
    measurements = json.loads(servo.read_bytes())
    metrics = score(csv, c, doc["scenes"][c["course"]]["gaps_m"])
    tick_data = clocks(csv, c["profile"], waits)
    check_servo(measurements, evaluation.ACTIVE.get(c["profile"], "baseline"), tick_data["ticks"], metrics["stop"])
    verified = dict(**c, actor=name, servo=measurements)
    verified.update(metrics)
    verified.update(tick_data)
    require(all(row[k] == value for k, value in verified.items()), f"Changed score or metadata: {key}")
    if rerun:
      with tempfile.TemporaryDirectory() as tmp:
        log, active = Path(tmp)/"run.csv", Path(tmp)/"run.json"
        cmd = [build/"g1_cpp_sim", root/(c["course"]+".mjb"), root/models[name]["relative_path"],
               root/name/"meta.txt", str(c["duration_s"]), str(c["speed_cm_s"]/100), "0", "0", "0.73",
               log, *c["flags"], "--servo-report", active]
        proc = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
        check(log, row["csv_sha256"])
        check(active, row["servo_sha256"])
        require(proc.stdout.strip() == row["cpp"], f"Changed native result: {key}")
    return verified

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    checked = list(pool.map(one, result["episodes"]))
  stats, paired = evaluation.aggregate(checked, cases)
  require(stats == result["stats"] and paired == result["paired"], "Changed totals or paired comparisons")
  return dict(actors=list(models), episodes=len(checked), ticks=sum(r["ticks"] for r in checked),
              native_regenerated=rerun, summary_sha256=hashlib.sha256(report).hexdigest())


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_adaptation/eval"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  p.add_argument("--rerun", action="store_true", help="Also regenerate all CSV and servo files in temporary folders.")
  p.add_argument("--full", action="store_true", help="Require both seeds in each of the three arms.")
  args = p.parse_args()
  print(json.dumps(recheck(args.root, args.build_dir, args.jobs, args.rerun, args.full)))
