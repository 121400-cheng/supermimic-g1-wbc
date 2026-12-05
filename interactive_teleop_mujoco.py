"""Interactive Keyboard-Controlled 500Hz MuJoCo Teleop Demo for Unitree G1 ONNX Policies.

Controls (in MuJoCo viewer window or terminal):
  W / S : Forward / backward velocity (vx)
  A / D : Lateral strafe velocity (vy)
  Q / E : Yaw turn rate (wz)
  R / F : Raise / lower pelvis height (h_cmd in [0.48m, 0.76m])
  SPACE : Inject random 120N lateral/longitudinal torso push impulse (Push Recovery demo!)
  X     : Zero velocity stop
  ESC   : Exit

Example:
  python interactive_teleop_mujoco.py --onnx results/onnx/policy_unified_flagship_g1.onnx --scene unified_gauntlet
  python interactive_teleop_mujoco.py --onnx results/onnx/policy_perceptive_g1.onnx --scene gap_28cm
"""

from __future__ import annotations

import argparse
import collections
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from mujoco_deploy_utils import (
  SCAN_NUM_RAYS,
  OnnxG1DeployHarness,
  build_deploy_scene,
  compute_mujoco_height_scan,
)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--onnx",
    type=Path,
    default=Path("results/onnx/policy_unified_flagship_g1.onnx"),
  )
  parser.add_argument(
    "--scene",
    choices=("flat", "gate", "stairs", "rubble", "slope", "unified_gauntlet", "gap_28cm", "stairs_15cm"),
    default="unified_gauntlet",
  )
  parser.add_argument("--delay-ms", type=int, default=16)
  args = parser.parse_args()

  m = build_deploy_scene(args.scene, 0.26 if args.scene == "gap_28cm" else 0.0)
  harness = OnnxG1DeployHarness(m, args.onnx)
  d = mujoco.MjData(m)
  mujoco.mj_resetData(m, d)
  d.qpos[0:3] = [0.0, 0.0, 0.76]
  d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  d.qpos[harness.qpos_idx] = harness.default_jpos
  init_ctrl = np.zeros(m.nu, dtype=np.float64)
  init_ctrl[harness.ctrl_idx] = harness.default_jpos
  d.ctrl[:] = init_ctrl
  mujoco.mj_forward(m, d)

  cmd = np.array([0.0, 0.0, 0.0, 0.73], dtype=np.float32)
  push_pending = [False]
  rng = np.random.default_rng(42)

  def key_callback(keycode: int) -> None:
    ch = chr(keycode).lower() if 32 <= keycode < 127 else ""
    if ch == "w":
      cmd[0] = min(1.2, cmd[0] + 0.15)
    elif ch == "s":
      cmd[0] = max(-0.6, cmd[0] - 0.15)
    elif ch == "a":
      cmd[1] = min(0.5, cmd[1] + 0.15)
    elif ch == "d":
      cmd[1] = max(-0.5, cmd[1] - 0.15)
    elif ch == "q":
      cmd[2] = min(1.2, cmd[2] + 0.20)
    elif ch == "e":
      cmd[2] = max(-1.2, cmd[2] - 0.20)
    elif ch == "r":
      cmd[3] = min(0.76, cmd[3] + 0.04)
    elif ch == "f":
      cmd[3] = max(0.48, cmd[3] - 0.04)
    elif ch == "x":
      cmd[:3] = 0.0
    elif keycode == 32:
      push_pending[0] = True
    print(f"[CMD] vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f} h={cmd[3]:.2f}m", flush=True)

  def read_sensors():
    rot = d.xmat[harness.pelvis_id].reshape(3, 3)
    pg = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    av = d.sensordata[harness.imu_adr : harness.imu_adr + 3].astype(np.float32)
    jp = d.qpos[harness.qpos_idx].astype(np.float32) - harness.default_jpos
    jv = d.qvel[harness.qvel_idx].astype(np.float32)
    return (pg, av, jp, jv)

  delay_sub = max(0, args.delay_ms // 2)
  sens_fifo = collections.deque([read_sensors()] * (delay_sub // 2 + 1), maxlen=delay_sub // 2 + 1)
  ctrl_fifo = collections.deque([init_ctrl.copy()] * (delay_sub - delay_sub // 2 + 1), maxlen=delay_sub - delay_sub // 2 + 1)

  s0 = read_sensors()
  buf_g = np.repeat(s0[0][None, :], 10, axis=0)
  buf_w = np.repeat(s0[1][None, :], 10, axis=0)
  buf_jp = np.repeat(s0[2][None, :], 10, axis=0)
  buf_jv = np.repeat(s0[3][None, :], 10, axis=0)
  buf_a = np.zeros((10, 29), dtype=np.float32)
  last_a = np.zeros(29, dtype=np.float32)

  print(f"[TELEOP] Loaded {args.onnx.name} (dim={harness.input_dim}) on scene={args.scene}", flush=True)
  print("[TELEOP] Keys: W/S=vx, A/D=vy, Q/E=wz, R/F=height, SPACE=120N push, X=stop", flush=True)

  with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
    while viewer.is_running():
      t0 = time.perf_counter()
      g, w_imu, jp, jv = sens_fifo[0]
      buf_g = np.roll(buf_g, -1, 0); buf_g[-1] = g
      buf_w = np.roll(buf_w, -1, 0); buf_w[-1] = w_imu
      buf_jp = np.roll(buf_jp, -1, 0); buf_jp[-1] = jp
      buf_jv = np.roll(buf_jv, -1, 0); buf_jv[-1] = jv
      buf_a = np.roll(buf_a, -1, 0); buf_a[-1] = last_a

      parts = [buf_g.reshape(-1), buf_w.reshape(-1), buf_jp.reshape(-1), buf_jv.reshape(-1), buf_a.reshape(-1), cmd[: harness.cmd_dim]]
      if harness.has_height_scan:
        parts.append(compute_mujoco_height_scan(m, d, harness.pelvis_id))
      obs = np.concatenate(parts)[None, :]
      raw_a = harness.sess.run(["actions"], {"obs": obs})[0][0].astype(np.float32)
      last_a = raw_a.copy()

      q_sp = harness.default_jpos + harness.action_scale * raw_a
      new_ctrl = np.zeros(m.nu, dtype=np.float64)
      new_ctrl[harness.ctrl_idx] = np.clip(
        q_sp, m.actuator_ctrlrange[harness.ctrl_idx, 0], m.actuator_ctrlrange[harness.ctrl_idx, 1]
      )

      if push_pending[0]:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        d.xfrc_applied[harness.torso_id, 0] = 120.0 * math.cos(ang)
        d.xfrc_applied[harness.torso_id, 1] = 120.0 * math.sin(ang)
        push_pending[0] = False
      else:
        d.xfrc_applied[harness.torso_id, :] = 0.0

      for _ in range(10):
        ctrl_fifo.append(new_ctrl)
        d.ctrl[:] = ctrl_fifo[0]
        mujoco.mj_step(m, d)
        sens_fifo.append(read_sensors())

      viewer.cam.lookat[:] = d.xpos[harness.pelvis_id]
      viewer.sync()
      dt_rem = 0.02 - (time.perf_counter() - t0)
      if dt_rem > 0:
        time.sleep(dt_rem)


if __name__ == "__main__":
  main()
