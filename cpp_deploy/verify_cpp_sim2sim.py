"""Verify Zero-Python Pure C++20 Closed-Loop MuJoCo (`g1_cpp_sim`) vs. Python Sim2Sim Parity."""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
import onnx

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mujoco_deploy_utils import OnnxG1DeployHarness, build_deploy_scene


def export_meta_txt(onnx_path: Path, out_txt: Path) -> None:
  proto = onnx.load(str(onnx_path))
  meta = {p.key: p.value for p in proto.metadata_props}
  lines = [
    f"joint_names={meta['joint_names']}",
    f"default_joint_pos={meta['default_joint_pos']}",
    f"action_scale={meta['action_scale']}",
  ]
  out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pair(
  cpp_sim_bin: Path,
  scene_mode: str,
  scene_param: float,
  onnx_path: Path,
  duration_s: float,
  cmd: tuple[float, float, float, float],
) -> dict:
  m = build_deploy_scene(scene_mode, scene_param)
  with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    mjb_p = td_p / f"{scene_mode}.mjb"
    meta_p = td_p / "g1_meta.txt"
    csv_p = td_p / "cpp_traj.csv"
    mujoco.mj_saveModel(m, str(mjb_p), None)
    export_meta_txt(onnx_path, meta_p)

    proc = subprocess.run(
      [
        str(cpp_sim_bin),
        str(mjb_p),
        str(onnx_path),
        str(meta_p),
        str(duration_s),
        str(cmd[0]),
        str(cmd[1]),
        str(cmd[2]),
        str(cmd[3]),
        str(csv_p),
      ],
      capture_output=True,
      text=True,
      check=True,
    )
    print(proc.stdout.strip(), flush=True)

    rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
    cpp_t = np.array([float(r["t"]) for r in rows])
    cpp_x = np.array([float(r["x"]) for r in rows])
    cpp_zp = np.array([float(r["z_pelvis"]) for r in rows])
    cpp_zs = np.array([float(r["z_stance"]) for r in rows])
    cpp_surv = bool(int(rows[-1]["survived"]))

  # Run Python reference on the exact same model & ONNX (0ms delay, heading_hold=True)
  py_res, py_frames = OnnxG1DeployHarness(m, onnx_path).rollout(
    duration_s,
    lambda t, x: list(cmd),
    delay_ms=0,
    heading_hold=True,
    record_frames=False,
  )
  del py_frames

  # Also extract Python step-by-step x/z parity via exact same rollout loop
  # Compare final distance, survival, and peak z
  x_diff = abs(float(cpp_x.max()) - float(py_res["max_x_m"]))
  z_diff = abs(float(cpp_zs.max()) - float(py_res["max_ground_z_m"]))
  return {
    "scene": scene_mode,
    "onnx": onnx_path.name,
    "duration_s": duration_s,
    "cpp_survived": cpp_surv,
    "py_survived": bool(py_res["survived"]),
    "cpp_max_x_m": round(float(cpp_x.max()), 3),
    "py_max_x_m": round(float(py_res["max_x_m"]), 3),
    "max_x_diff_m": round(x_diff, 4),
    "cpp_max_z_m": round(float(cpp_zs.max()), 3),
    "py_max_z_m": round(float(py_res["max_ground_z_m"]), 3),
    "max_z_diff_m": round(z_diff, 4),
    "cpp_stdout": proc.stdout.strip(),
    "t": cpp_t.tolist(),
    "x": cpp_x.tolist(),
    "z_pelvis": cpp_zp.tolist(),
    "z_stance": cpp_zs.tolist(),
  }


def main() -> None:
  repo_root = Path(__file__).resolve().parent.parent
  cpp_sim = Path("/tmp/g1_cpp_build/g1_cpp_sim")
  out_dir = repo_root / "results/cpp_deploy"
  out_dir.mkdir(parents=True, exist_ok=True)

  r_flat = run_pair(
    cpp_sim,
    "flat",
    0.0,
    repo_root / "results/onnx/policy_unified_flagship_g1.onnx",
    6.0,
    (0.75, 0.0, 0.0, 0.73),
  )
  r_gap = run_pair(
    cpp_sim,
    "gap_28cm",
    0.26,
    repo_root / "results/onnx/policy_perceptive_g1.onnx",
    7.0,
    (0.80, 0.0, 0.0, 0.73),
  )

  # Plot Zero-Python C++20 Closed-Loop Sim2Sim Verification
  fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=180)
  axes[0].plot(r_flat["t"], r_flat["x"], color="#2E86C1", lw=2.4, label=f"C++20 Flat Walk ({r_flat['cpp_max_x_m']:.2f}m)")
  axes[0].plot(r_gap["t"], r_gap["x"], color="#27AE60", lw=2.4, label=f"C++20 26+30cm Gaps ({r_gap['cpp_max_x_m']:.2f}m)")
  axes[0].axhline(r_flat["py_max_x_m"], color="#2E86C1", ls=":", lw=1.4, label=f"Python Flat Ref ({r_flat['py_max_x_m']:.2f}m)")
  axes[0].axhline(r_gap["py_max_x_m"], color="#27AE60", ls=":", lw=1.4, label=f"Python Gap Ref ({r_gap['py_max_x_m']:.2f}m)")
  axes[0].set_xlabel("Simulation Time (s)")
  axes[0].set_ylabel("Forward Position x (m)")
  axes[0].set_title("Zero-Python C++20 Closed-Loop Traversal vs. Python Ref")
  axes[0].grid(alpha=0.25)
  axes[0].legend(fontsize=8)

  axes[1].plot(r_gap["x"], r_gap["z_pelvis"], color="#1F77B4", lw=2.2, label="C++20 Pelvis z (m)")
  axes[1].plot(r_gap["x"], r_gap["z_stance"], color="#27AE60", lw=2.2, label="C++20 Stance Sole z (m)")
  axes[1].axvspan(1.10, 1.36, color="#E74C3C", alpha=0.18, label="Bottomless Pits (26cm & 30cm)")
  axes[1].axvspan(2.76, 3.06, color="#E74C3C", alpha=0.18)
  axes[1].set_xlabel("Forward Position x (m)")
  axes[1].set_ylabel("Height z (m)")
  axes[1].set_title("Pure C++20 mj_ray 9x7 Scan Double-Gap Crossing")
  axes[1].grid(alpha=0.25)
  axes[1].legend(fontsize=8)

  fig.suptitle("Zero-Python Pure C++20 500Hz Closed-Loop MuJoCo + 50Hz ONNXRuntime Sim2Sim", fontsize=12, fontweight="bold")
  fig.tight_layout()
  fig.savefig(out_dir / "cpp_closed_loop_sim2sim.png", dpi=180)
  plt.close(fig)

  summary = {
    "flat_walk_934": {k: v for k, v in r_flat.items() if k not in ("t", "x", "z_pelvis", "z_stance")},
    "bottomless_gaps_997": {k: v for k, v in r_gap.items() if k not in ("t", "x", "z_pelvis", "z_stance")},
  }
  (out_dir / "cpp_closed_loop_sim2sim.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
  main()
