"""Export six-joint receiver traces from the 20 frozen, unperturbed 8 + 8 ms trials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from cpp_deploy.run_sil import TRACE
from tools.fit_anchor_g1 import JOINTS
from tools.servo_coverage import FROZEN, align, sha


def check(path, digest):
  if sha(path) != digest:
    raise ValueError(f"Changed input or telemetry: {path}")


def export(root, build, dest, jobs):
  base = root / "eval"
  check(base / "matrix.json", FROZEN)
  matrix = json.loads((base / "matrix.json").read_bytes())
  summary = json.loads((base / "summary.json").read_bytes())
  stress = json.loads(Path("review/g1-servo-stress.json").read_bytes())
  cases = [c for c in matrix["protocol"]["cases"] if c["profile"] == "fixed"]
  actors = ["control_s1", "timed_s2"]
  if (not summary["complete"] or summary["matrix_sha256"] != FROZEN or stress["matrix_sha256"] != FROZEN
      or stress["actors"] != actors or len(cases) != 10 or [c["case"] for c in cases] != stress["cases"]):
    raise ValueError("Expected the complete frozen servo study")
  for key in ("g1_cpp_sim", "libg1_controller.so"):
    check(build / key, matrix["protocol"]["hashes"][key])
  for key, scene in matrix["scenes"].items():
    check(base / f"{key}.mjb", scene["sha256"])
  paths = {}
  for actor in actors:
    info = summary["models"][actor]
    model, meta = base / info["relative_path"], base / actor / "meta.txt"
    check(model, info["sha256"])
    check(model, stress["models"][actor])
    check(meta, info["meta_sha256"])
    cfg = dict(line.split("=", 1) for line in meta.read_text().splitlines())
    ids = [cfg["joint_names"].split(",").index(name + "_joint") for name in JOINTS]
    paths[actor] = model, meta, ids, np.array(cfg["default_joint_pos"].split(","), dtype=np.float32)
  refs = {(r["actor"], r["case"]): r for r in summary["episodes"]}
  if dest.exists():
    raise FileExistsError(dest)
  dest.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
    folder = Path(temp) / "data"
    folder.mkdir()

    def replay(job):
      actor, c = job
      key = c["case"]
      row = refs[actor, key]
      check(base / row["csv"], row["csv_sha256"])
      model, meta, ids, default = paths[actor]
      with tempfile.TemporaryDirectory() as tmp:
        csv, trace = Path(tmp)/"replay.csv", Path(tmp)/"trace.bin"
        subprocess.run([build/"g1_cpp_sim", base/(c["course"] + ".mjb"), model, meta,
                        str(c["duration_s"]), str(c["speed_cm_s"]/100), "0", "0", "0.73",
                        csv, *c["flags"], "--trace", trace], check=True, stdout=subprocess.PIPE)
        check(csv, row["csv_sha256"])
        with csv.open() as f:
          col = next(f).strip().split(",").index("packet_seq")
          seq = np.loadtxt(f, delimiter=",", usecols=col, dtype=np.int64)
        if trace.stat().st_size != len(seq) * TRACE.itemsize:
          raise ValueError(f"Truncated trace for {actor}/{key}")
        frames = np.fromfile(trace, dtype=TRACE)
        t, u, q, dq = align(frames, seq, 4, ids, default)
      path = folder / f"{actor}__{key}.npz"
      signals = {k: np.asarray(x, dtype=np.float64) for k, x in (("u", u), ("q", q), ("dq", dq))}
      if not len(t) or any(v.shape != (len(t), 6) or not np.isfinite(v).all() for v in signals.values()):
        raise ValueError("Invalid aligned measurements")
      np.savez_compressed(path, t=np.asarray(t, dtype=np.int64), **signals)
      return dict(actor=actor, case=key, scene=c["scene"], file=path.name, sha256=sha(path),
                  csv_sha256=row["csv_sha256"], samples=len(t), original_ticks=len(seq))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
      episodes = list(pool.map(replay, ((a, c) for a in actors for c in cases)))
    index = dict(actors=actors, joints=JOINTS, episodes=episodes, matrix_sha256=FROZEN,
                 models=stress["models"], time_unit="ns", period_ns=2_000_000,
                 sensor_ms=8, actuator_ms=8, trailing_ticks_excluded=4,
                 binary_sha256=sha(build/"g1_cpp_sim"), controller_sha256=sha(build/"libg1_controller.so"))
    (folder/"index.json").write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
    folder.rename(dest)
    print(dest, len(episodes), "verified episodes,", sum(r["samples"] for r in episodes), "samples")


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_alignment"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_showcase_build"))
  p.add_argument("--output-dir", type=Path, default=Path("runs/g1_sysid/shadow_inputs"))
  p.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3))
  args = p.parse_args()
  export(args.root, args.build_dir, args.output_dir, args.jobs)
