"""Standalone Zero-PyTorch Sim-to-Sim Deployment & Disturbance-Rejection Suite (Unitree G1).

Validates the exported ONNX controller (`policy_velocity_rl_g1.onnx`) in an independent
standard CPU C-MuJoCo physics solver (`500 Hz` Newton solver, 10x decimation -> `50 Hz` control)
WITHOUT importing `torch`, `supermimic`, `mjlab`, or `mujoco_warp`:

1. Metadata-Driven Hardware Alignment:
   - Parses joint order, PD stiffness/damping, default posture, and torque-proxy action_scale
     directly from ONNX metadata; verifies failure mode when joint->actuator permutation is omitted.
2. Cross-Solver + Sensor-Noise Omnidirectional Tracking (`500 Hz` C-MuJoCo vs `200 Hz` GPU Warp).
3. Unseen External Impulse Push-Recovery Sweep (`xfrc_applied` on pelvis, 4 directions, 40~280 N):
   - Tests SuperMimic's deterministic-WM claim (zero push perturbations during training!).
4. Out-of-Domain Black-Ice Friction Extrapolation (`mu = 0.60 -> 0.10`, below training `[0.3, 1.2]`).
5. Records a 10s Sim-to-Sim Push & Ice Recovery GIF with 3D external force vector arrows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ensure_mjb_scene(mjb_path: Path) -> None:
  """Compile Unitree G1 MjSpec to a standalone binary .mjb once if not yet cached."""
  if mjb_path.exists():
    return
  mjb_path.parent.mkdir(parents=True, exist_ok=True)
  code = (
    "import mujoco; from mjlab.scene import Scene; "
    "from mjlab.tasks.registry import load_env_cfg; import supermimic.tasks; "
    "cfg = load_env_cfg('SuperMimic-MaxCoord-G1', play=True); "
    "m = Scene(cfg.scene, device='cpu').spec.compile(); "
    f"mujoco.mj_saveModel(m, {str(mjb_path)!r}, None)"
  )
  subprocess.run([sys.executable, "-c", code], check=True)


def yaw_inverse_rotate(quat_wxyz: np.ndarray, vec_w: np.ndarray) -> np.ndarray:
  """Rotate world vector into robot heading frame (inverse yaw only)."""
  w, x, y, z = quat_wxyz
  yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array(
    [c * vec_w[0] + s * vec_w[1], -s * vec_w[0] + c * vec_w[1], vec_w[2]],
    dtype=np.float32,
  )


class PureOnnxWbcController:
  """C++-style zero-PyTorch ONNX whole-body controller reading contract from ONNX metadata."""

  def __init__(
    self,
    onnx_path: Path,
    mj_model: mujoco.MjModel,
    permute_actuators: bool = True,
  ):
    assert "torch" not in sys.modules, "Sim-to-Sim controller must be 100% PyTorch-free!"
    assert "supermimic" not in sys.modules, "Sim-to-Sim controller must not import supermimic!"

    proto = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in proto.metadata_props}

    self.joint_names = [s.strip() for s in meta["joint_names"].split(",")]
    self.default_joint_pos = np.array(
      [float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32
    )
    self.action_scale = np.array(
      [float(x) for x in meta["action_scale"].split(",")], dtype=np.float32
    )
    hist_lens = [int(float(x)) for x in meta["observation_history_lengths"].split(",")]
    self.history_length = hist_lens[0]
    self.num_joints = len(self.joint_names)

    self.sess = ort.InferenceSession(
      str(onnx_path), providers=["CPUExecutionProvider"]
    )

    # Map ONNX policy joint order -> MuJoCo qpos, qvel, and ctrl indices
    qpos_idx, qvel_idx, ctrl_idx = [], [], []
    act_name_to_id = {
      mj_model.actuator(i).name.split("/")[-1]: i for i in range(mj_model.nu)
    }
    jnt_name_to_id = {
      mj_model.joint(i).name.split("/")[-1]: i for i in range(mj_model.njnt)
    }

    for i, jname in enumerate(self.joint_names):
      jid = jnt_name_to_id[jname]
      qpos_idx.append(int(mj_model.jnt_qposadr[jid]))
      qvel_idx.append(int(mj_model.jnt_dofadr[jid]))
      ctrl_idx.append(act_name_to_id[jname] if permute_actuators else i)

    self.qpos_idx = np.array(qpos_idx, dtype=np.int32)
    self.qvel_idx = np.array(qvel_idx, dtype=np.int32)
    self.ctrl_idx = np.array(ctrl_idx, dtype=np.int32)

    self.pelvis_id = mujoco.mj_name2id(
      mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis"
    )
    imu_sid = mujoco.mj_name2id(
      mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel"
    )
    self.imu_adr = int(mj_model.sensor_adr[imu_sid])
    self.ctrl_low = mj_model.actuator_ctrlrange[:, 0].copy()
    self.ctrl_high = mj_model.actuator_ctrlrange[:, 1].copy()

    self.last_action = np.zeros(self.num_joints, dtype=np.float32)
    self.buf_grav = np.zeros((self.history_length, 3), dtype=np.float32)
    self.buf_ang = np.zeros((self.history_length, 3), dtype=np.float32)
    self.buf_jpos = np.zeros((self.history_length, self.num_joints), dtype=np.float32)
    self.buf_jvel = np.zeros((self.history_length, self.num_joints), dtype=np.float32)
    self.buf_act = np.zeros((self.history_length, self.num_joints), dtype=np.float32)

  def reset_robot_and_buffers(
    self,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    rng: np.random.Generator | None = None,
    noisy: bool = False,
  ) -> None:
    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.qpos[0:3] = [0.0, 0.0, 0.76]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mj_data.qpos[self.qpos_idx] = self.default_joint_pos
    mj_data.ctrl[self.ctrl_idx] = self.default_joint_pos
    mujoco.mj_forward(mj_model, mj_data)

    self.last_action.fill(0.0)
    g, w, jp, jv = self._read_sensors(mj_data, rng if noisy else None)
    self.buf_grav[:] = g
    self.buf_ang[:] = w
    self.buf_jpos[:] = jp
    self.buf_jvel[:] = jv
    self.buf_act.fill(0.0)

  def _read_sensors(
    self, mj_data: mujoco.MjData, rng: np.random.Generator | None = None
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rot = mj_data.xmat[self.pelvis_id].reshape(3, 3)
    proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    ang_vel = mj_data.sensordata[self.imu_adr : self.imu_adr + 3].astype(np.float32)
    jpos_rel = (
      mj_data.qpos[self.qpos_idx].astype(np.float32) - self.default_joint_pos
    )
    jvel = mj_data.qvel[self.qvel_idx].astype(np.float32)

    if rng is not None:
      proj_grav = proj_grav + rng.uniform(-0.05, 0.05, size=3).astype(np.float32)
      ang_vel = ang_vel + rng.uniform(-0.20, 0.20, size=3).astype(np.float32)
      jpos_rel = jpos_rel + rng.uniform(-0.01, 0.01, size=self.num_joints).astype(np.float32)
      jvel = jvel + rng.uniform(-0.50, 0.50, size=self.num_joints).astype(np.float32)
    return proj_grav, ang_vel, jpos_rel, jvel

  def step_policy(
    self,
    mj_data: mujoco.MjData,
    cmd_twist: np.ndarray,
    rng: np.random.Generator | None = None,
  ) -> np.ndarray:
    g, w, jp, jv = self._read_sensors(mj_data, rng)
    self.buf_grav = np.roll(self.buf_grav, -1, axis=0)
    self.buf_ang = np.roll(self.buf_ang, -1, axis=0)
    self.buf_jpos = np.roll(self.buf_jpos, -1, axis=0)
    self.buf_jvel = np.roll(self.buf_jvel, -1, axis=0)
    self.buf_act = np.roll(self.buf_act, -1, axis=0)

    self.buf_grav[-1] = g
    self.buf_ang[-1] = w
    self.buf_jpos[-1] = jp
    self.buf_jvel[-1] = jv
    self.buf_act[-1] = self.last_action

    # Term-Major memory layout matching C++ ObservationManager + ONNX input contract
    obs_933 = np.concatenate(
      [
        self.buf_grav.reshape(-1),
        self.buf_ang.reshape(-1),
        self.buf_jpos.reshape(-1),
        self.buf_jvel.reshape(-1),
        self.buf_act.reshape(-1),
        np.asarray(cmd_twist, dtype=np.float32),
      ]
    )[None, :]

    raw_act = self.sess.run(["actions"], {"obs": obs_933})[0][0].astype(np.float32)
    self.last_action = raw_act.copy()

    q_target = self.default_joint_pos + self.action_scale * raw_act
    ctrl = np.zeros_like(mj_data.ctrl)
    ctrl[self.ctrl_idx] = q_target
    mj_data.ctrl[:] = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
    return raw_act


def check_fallen(mj_data: mujoco.MjData, pelvis_id: int) -> tuple[bool, float]:
  h_root = float(mj_data.xpos[pelvis_id, 2])
  rot = mj_data.xmat[pelvis_id].reshape(3, 3)
  cos_tilt = float(np.clip(rot[2, 2], -1.0, 1.0))
  tilt_deg = math.degrees(math.acos(cos_tilt))
  # Table A.6 fall criterion: h_root < 0.35 m or 1 + u_z > 0.7 (u_z = -cos_tilt > -0.3 -> tilt > 72.5 deg)
  u_z = -cos_tilt
  fallen = (h_root < 0.35) or ((1.0 + u_z) > 0.7)
  return fallen, tilt_deg


def set_surface_friction(mj_model: mujoco.MjModel, mu: float) -> None:
  for i in range(mj_model.ngeom):
    name = mj_model.geom(i).name
    if i == 0 or "terrain" in name or "foot" in name:
      mj_model.geom_friction[i, 0] = mu


def run_episode(
  mj_model: mujoco.MjModel,
  ctrl: PureOnnxWbcController,
  duration_s: float = 6.0,
  cmd_fn=lambda t: np.array([0.5, 0.0, 0.0], dtype=np.float32),
  push_fn=None,
  friction_fn=None,
  noisy: bool = True,
  seed: int = 42,
) -> dict:
  mj_data = mujoco.MjData(mj_model)
  rng = np.random.default_rng(seed) if noisy else None
  set_surface_friction(mj_model, 0.60)
  ctrl.reset_robot_and_buffers(mj_model, mj_data, rng=rng, noisy=noisy)

  substeps = int(round(0.02 / mj_model.opt.timestep))  # 10 substeps @ 500Hz = 50Hz control
  n_steps = int(round(duration_s / 0.02))

  trace = {
    "t": [],
    "vx": [],
    "vy": [],
    "wz": [],
    "vx_cmd": [],
    "vy_cmd": [],
    "wz_cmd": [],
    "tilt_deg": [],
    "h_root": [],
    "push_fx": [],
    "push_fy": [],
    "mu": [],
  }
  survived = True
  fall_time = duration_s

  for step in range(n_steps):
    t = step * 0.02
    if friction_fn is not None:
      mu_now = float(friction_fn(t))
      set_surface_friction(mj_model, mu_now)
    else:
      mu_now = 0.60

    cmd = cmd_fn(t)
    ctrl.step_policy(mj_data, cmd, rng=rng)

    f_world = np.zeros(3, dtype=np.float64)
    if push_fn is not None:
      f_body = push_fn(t)
      if np.linalg.norm(f_body) > 0:
        # Rotate heading-relative push into world frame so push direction is consistent with robot heading
        q = mj_data.qpos[3:7]
        yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
        c, s = math.cos(yaw), math.sin(yaw)
        f_world = np.array([c * f_body[0] - s * f_body[1], s * f_body[0] + c * f_body[1], f_body[2]])

    for _ in range(substeps):
      mj_data.xfrc_applied[ctrl.pelvis_id, :3] = f_world
      mujoco.mj_step(mj_model, mj_data)
    mj_data.xfrc_applied[ctrl.pelvis_id, :] = 0.0

    v_h = yaw_inverse_rotate(mj_data.qpos[3:7], mj_data.qvel[0:3])
    wz = float(mj_data.sensordata[ctrl.imu_adr + 2])
    fallen, tilt_deg = check_fallen(mj_data, ctrl.pelvis_id)

    trace["t"].append(round(t, 3))
    trace["vx"].append(float(v_h[0]))
    trace["vy"].append(float(v_h[1]))
    trace["wz"].append(wz)
    trace["vx_cmd"].append(float(cmd[0]))
    trace["vy_cmd"].append(float(cmd[1]))
    trace["wz_cmd"].append(float(cmd[2]))
    trace["tilt_deg"].append(tilt_deg)
    trace["h_root"].append(float(mj_data.xpos[ctrl.pelvis_id, 2]))
    trace["push_fx"].append(float(f_world[0]))
    trace["push_fy"].append(float(f_world[1]))
    trace["mu"].append(mu_now)

    if fallen:
      survived = False
      fall_time = round(t, 3)
      break

  set_surface_friction(mj_model, 0.60)
  return {
    "survived": survived,
    "fall_time_s": fall_time,
    "max_tilt_deg": round(float(max(trace["tilt_deg"])), 2),
    "min_height_m": round(float(min(trace["h_root"])), 3),
    "trace": trace,
  }


def load_font(size: int, bold: bool = False):
  candidates = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if bold
    else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
  ]
  for p in candidates:
    if os.path.exists(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def add_force_arrow_to_scene(
  scn: mujoco.MjvScene, start_pos: np.ndarray, force_vec: np.ndarray
) -> None:
  """Draw a bright 3D red force vector arrow pointing into the pelvis in MuJoCo MjvScene."""
  f_norm = float(np.linalg.norm(force_vec))
  if f_norm < 1.0 or scn.ngeom >= scn.maxgeom:
    return
  direction = force_vec / f_norm
  arrow_len = min(0.75, 0.22 + 0.0035 * f_norm)
  # Arrow starts outside the body and points inward to the pelvis impact point
  p_to = start_pos - direction * 0.06
  p_from = p_to - direction * arrow_len

  geom = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    geom,
    mujoco.mjtGeom.mjGEOM_ARROW,
    np.zeros(3),
    np.zeros(3),
    np.eye(3).flatten(),
    np.array([1.0, 0.12, 0.12, 1.0], dtype=np.float32),
  )
  geom.emission = 0.75
  mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.026, p_from, p_to)
  scn.ngeom += 1


def record_sim2sim_gif(
  mj_model: mujoco.MjModel,
  ctrl: PureOnnxWbcController,
  lateral_push_n: float,
  backward_push_n: float,
  out_gif: Path,
  out_mp4: Path,
) -> None:
  """Record a 10s (250 frames @ 25fps) Sim-to-Sim Push-Recovery & Black-Ice Showcase GIF."""
  mj_data = mujoco.MjData(mj_model)
  rng = np.random.default_rng(7)
  set_surface_friction(mj_model, 0.60)
  ctrl.reset_robot_and_buffers(mj_model, mj_data, rng=rng, noisy=True)

  width, height = 768, 480
  renderer = mujoco.Renderer(mj_model, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = 2.65
  cam.elevation = -17.0
  cam.azimuth = 132.0

  font_title = load_font(17, bold=True)
  font_sub = load_font(14, bold=True)
  font_body = load_font(13, bold=False)

  substeps = int(round(0.02 / mj_model.opt.timestep))
  frames_rgb: list[np.ndarray] = []

  for step in range(500):  # 10.0s @ 50Hz
    t = step * 0.02
    # Continuous 10s scenario:
    # 0.0-1.6s: Accelerate to +0.55 m/s walk (mu=0.60)
    # 1.6-1.8s: Heavy LATERAL SHOVE (+Fy) with 3D red force arrow!
    # 1.8-4.5s: Cross-step recovery & continue walking
    # 4.5-7.2s: Enter BLACK ICE (mu=0.14) + LATERAL CRAB-WALK (+0.30 m/s vy)
    # 7.2-7.4s: Heavy FORWARD/BACKWARD SHOVE (-Fx) & recover to stop!
    if t < 4.5:
      cmd = np.array([0.55, 0.0, 0.0], dtype=np.float32)
      mu_now = 0.60
      stage = "1/3 Walk + Sudden Pelvis Lateral Shove" if t < 3.2 else "1/3 Balance Recovered (Zero Push Training!)"
    elif t < 7.0:
      cmd = np.array([0.20, 0.30, 0.0], dtype=np.float32)
      mu_now = 0.14
      stage = "2/3 Black-Ice Patch (mu=0.14) + Crab-Walk"
    else:
      cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
      mu_now = 0.50
      stage = "3/3 Backward Impulse Shove -> Stand Recovery"

    set_surface_friction(mj_model, mu_now)
    ctrl.step_policy(mj_data, cmd, rng=rng)

    f_body = np.zeros(3)
    if 1.60 <= t < 1.80:
      f_body = np.array([0.0, lateral_push_n, 0.0])
    elif 7.20 <= t < 7.40:
      f_body = np.array([-backward_push_n, 0.0, 0.0])

    q = mj_data.qpos[3:7]
    yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
    c, s = math.cos(yaw), math.sin(yaw)
    f_world = np.array([c * f_body[0] - s * f_body[1], s * f_body[0] + c * f_body[1], 0.0])

    for _ in range(substeps):
      mj_data.xfrc_applied[ctrl.pelvis_id, :3] = f_world
      mujoco.mj_step(mj_model, mj_data)
    mj_data.xfrc_applied[ctrl.pelvis_id, :] = 0.0

    if step % 2 == 0:
      pelvis_pos = mj_data.xpos[ctrl.pelvis_id].copy()
      cam.lookat[:] = [pelvis_pos[0], pelvis_pos[1], 0.72]
      renderer.update_scene(mj_data, camera=cam)
      if np.linalg.norm(f_world) > 1.0:
        add_force_arrow_to_scene(renderer.scene, pelvis_pos, f_world)
      img = renderer.render()

      v_h = yaw_inverse_rotate(mj_data.qpos[3:7], mj_data.qvel[0:3])
      _, tilt_deg = check_fallen(mj_data, ctrl.pelvis_id)
      f_mag = float(np.linalg.norm(f_world))

      pil = Image.fromarray(img).convert("RGBA")
      overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
      draw = ImageDraw.Draw(overlay)
      draw.rounded_rectangle([(12, 10), (475, 138)], radius=10, fill=(12, 16, 26, 205), outline=(90, 140, 230, 180), width=1)
      draw.text((22, 16), "Pure ONNX Sim-to-Sim (500Hz C-MuJoCo, Zero PyTorch)", font=font_title, fill=(255, 255, 255, 255))
      draw.text((22, 40), stage, font=font_sub, fill=(115, 215, 255, 255))
      push_color = (255, 95, 95, 255) if f_mag > 1.0 else (195, 205, 220, 255)
      draw.text(
        (22, 64),
        f"Ext Force: {f_mag:5.0f} N  |  Friction mu: {mu_now:.2f}  |  Tilt: {tilt_deg:4.1f} deg",
        font=font_body,
        fill=push_color,
      )
      draw.text(
        (22, 86),
        f"Cmd [vx,vy]: [{cmd[0]:+.2f}, {cmd[1]:+.2f}]  |  Act [vx,vy]: [{v_h[0]:+.2f}, {v_h[1]:+.2f}] m/s",
        font=font_body,
        fill=(120, 245, 165, 255),
      )
      draw.text(
        (22, 108),
        f"Time: {t:4.1f}s / 10.0s  |  Sensor Noise: ON (IMU + Encoder)",
        font=font_body,
        fill=(210, 215, 230, 255),
      )
      frames_rgb.append(np.array(Image.alpha_composite(pil, overlay).convert("RGB")))

  renderer.close()
  set_surface_friction(mj_model, 0.60)

  out_gif.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(str(out_mp4), frames_rgb, fps=25, quality=8, macro_block_size=16)

  target_wh = (540, 338)
  resized = [Image.fromarray(f).resize(target_wh, Image.Resampling.LANCZOS) for f in frames_rgb]
  # Sample palette on frame 42 where the 3D crimson force arrow and red HUD alert are both visible!
  palette_src = resized[42].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
  pal_frames = [im.quantize(palette=palette_src, dither=Image.Dither.NONE) for im in resized]
  pal_frames[0].save(
    str(out_gif),
    save_all=True,
    append_images=pal_frames[1:],
    duration=40,
    loop=0,
    optimize=True,
  )


def plot_sim2sim_results(
  omni_res: dict,
  push_sweep: dict,
  lat_trace: dict,
  ice_res: dict,
  out_png: Path,
) -> None:
  fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))

  # Panel 1: 4-Directional Maximum Survivable Push Force Bar Chart
  ax = axes[0, 0]
  dirs = list(push_sweep.keys())
  max_forces = [push_sweep[d]["max_survivable_force_N"] for d in dirs]
  max_impulses = [push_sweep[d]["max_survivable_impulse_Ns"] for d in dirs]
  bars = ax.bar(dirs, max_forces, color=["#e05263", "#4c78a8", "#54a24b", "#f58518"], width=0.52)
  for b, f_n, imp in zip(bars, max_forces, max_impulses):
    ax.text(
      b.get_x() + b.get_width() / 2,
      b.get_height() + 4,
      f"{f_n} N\n({imp:.1f} N·s)",
      ha="center",
      va="bottom",
      fontsize=9,
      fontweight="bold",
    )
  ax.set_ylim(0, max(max_forces) * 1.25 + 20)
  ax.set_ylabel("Max Survivable 0.2s Pelvis Force (N)")
  ax.set_title("A. Unseen External Push Survival Limit (33.3 kg G1, Zero Push Training)")
  ax.grid(axis="y", alpha=0.25)

  # Panel 2: Time-Series Recovery Under Heavy Lateral Pelvis Impulse
  ax = axes[0, 1]
  t = lat_trace["t"]
  ax.axvspan(2.0, 2.2, color="crimson", alpha=0.18, label="0.2s Pelvis Shove Window")
  ax.plot(t, lat_trace["vy"], color="#e05263", lw=2.0, label="Actual Lateral vy (m/s)")
  ax.plot(t, lat_trace["vx"], color="#4c78a8", lw=1.8, label="Actual Forward vx (m/s)")
  ax.axhline(0.50, color="#4c78a8", ls="--", lw=1.2, alpha=0.7, label="Forward Cmd (0.50 m/s)")
  ax2 = ax.twinx()
  ax2.plot(t, lat_trace["tilt_deg"], color="darkorange", lw=1.5, ls=":", label="Torso Tilt (deg)")
  ax2.set_ylabel("Torso Tilt Angle (deg)", color="darkorange")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Heading Velocity (m/s)")
  ax.set_title(f"B. Lateral Impulse Recovery Trace ({lat_trace['force_N']} N Shove @ t=2.0s)")
  ax.grid(alpha=0.25)
  ax.legend(loc="upper right", fontsize=8)

  # Panel 3: Out-of-Domain Black-Ice Friction Extrapolation Sweep
  ax = axes[1, 0]
  mus = [str(k) for k in ice_res.keys()]
  tilts = [ice_res[k]["max_tilt_deg"] for k in ice_res]
  vxs = [ice_res[k]["steady_vx"] for k in ice_res]
  colors = ["#54a24b" if ice_res[k]["survived"] else "#d62728" for k in ice_res]
  b3 = ax.bar(mus, vxs, color=colors, width=0.5)
  ax.axhline(0.60, color="black", ls="--", lw=1.2, label="Target Walk vx = 0.60 m/s")
  ax.axvspan(2.5, len(mus) - 0.5, color="deepskyblue", alpha=0.12, label="Out-of-Training Friction (< 0.30)")
  for b, k in zip(b3, ice_res):
    status = "OK" if ice_res[k]["survived"] else "FALL"
    ax.text(
      b.get_x() + b.get_width() / 2,
      max(0.02, b.get_height()) + 0.02,
      f"{status}\n({ice_res[k]['max_tilt_deg']:.0f}°)",
      ha="center",
      fontsize=8.5,
    )
  ax.set_ylim(0, 0.82)
  ax.set_xlabel("Ground-Foot Tangential Friction Coefficient μ")
  ax.set_ylabel("Achieved Forward Speed (m/s)")
  ax.set_title("C. Out-of-Domain Black-Ice Friction Extrapolation (Training μ ∈ [0.3, 1.2])")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="upper right", fontsize=8)

  # Panel 4: Cross-Solver (500Hz C-MuJoCo + Sensor Noise) Omnidirectional Tracking
  ax = axes[1, 1]
  cases = list(omni_res.keys())
  cmd_vals = [omni_res[c]["target"] for c in cases]
  act_vals = [omni_res[c]["achieved"] for c in cases]
  x = np.arange(len(cases))
  w = 0.35
  ax.bar(x - w / 2, cmd_vals, w, label="Command Target", color="#9ecae1")
  ax.bar(x + w / 2, act_vals, w, label="500Hz C-MuJoCo + Noise (ONNX)", color="#2b8cbe")
  ax.set_xticks(x, cases, rotation=10)
  ax.set_ylabel("Steady-State Velocity (m/s or rad/s)")
  ax.set_title("D. Cross-Solver Sim-to-Sim Fidelity (200Hz GPU Warp -> 500Hz CPU MuJoCo)")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(fontsize=8.5)

  fig.suptitle(
    "Unitree G1 Pure-ONNX Sim-to-Sim Stress Benchmark (Zero PyTorch, 500Hz C-MuJoCo Newton Solver)",
    fontsize=13,
    fontweight="bold",
    y=0.995,
  )
  fig.tight_layout()
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=180)
  plt.close(fig)


def main() -> None:
  repo_root = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--onnx",
    type=Path,
    default=repo_root / "results/onnx/policy_velocity_rl_g1.onnx",
  )
  parser.add_argument(
    "--mjb",
    type=Path,
    default=repo_root / "results/sim2sim/g1_deploy_scene.mjb",
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=repo_root / "results/sim2sim",
  )
  parser.add_argument(
    "--gif-dir",
    type=Path,
    default=repo_root / "results/gifs",
  )
  args = parser.parse_args()

  ensure_mjb_scene(args.mjb)
  mj_model = mujoco.MjModel.from_binary_path(str(args.mjb))
  # Run standard C-MuJoCo at 500 Hz (0.002s) Newton solver -> true cross-rate & cross-solver Sim-to-Sim!
  mj_model.opt.timestep = 0.002

  ctrl = PureOnnxWbcController(args.onnx, mj_model, permute_actuators=True)

  print("=== [1/5] Verifying Hardware Joint->Actuator Permutation Alignment Trap ===")
  ctrl_unmapped = PureOnnxWbcController(args.onnx, mj_model, permute_actuators=False)
  unmapped_ep = run_episode(mj_model, ctrl_unmapped, duration_s=3.0, noisy=False)
  mapped_ep = run_episode(mj_model, ctrl, duration_s=3.0, noisy=True)
  print(
    f"  Without ONNX joint_names->actuator mapping: survived={unmapped_ep['survived']}, "
    f"fell at t={unmapped_ep['fall_time_s']}s (max tilt={unmapped_ep['max_tilt_deg']} deg)"
  )
  print(
    f"  With ONNX metadata mapping (+ sensor noise): survived={mapped_ep['survived']}, "
    f"max tilt={mapped_ep['max_tilt_deg']} deg"
  )

  print("=== [2/5] Cross-Solver (500Hz C-MuJoCo + Full Sensor Noise) Omnidirectional Tracking ===")
  omni_specs = [
    ("Forward Walk\n(+0.80 m/s)", np.array([0.80, 0.0, 0.0], dtype=np.float32), "vx", 0.80),
    ("Lateral Crab-Walk\n(+0.30 m/s)", np.array([0.0, 0.30, 0.0], dtype=np.float32), "vy", 0.30),
    ("In-Place Spin\n(+0.60 rad/s)", np.array([0.0, 0.0, 0.60], dtype=np.float32), "wz", 0.60),
  ]
  omni_res = {}
  for label, cmd_vec, key, target in omni_specs:
    ep = run_episode(mj_model, ctrl, duration_s=5.0, cmd_fn=lambda t, c=cmd_vec: c, noisy=True)
    steady = float(np.mean(ep["trace"][key][-50:]))
    clean_label = label.replace("\n", " ")
    omni_res[label] = {
      "target": target,
      "achieved": round(steady, 4),
      "mae": round(abs(steady - target), 4),
      "survived": ep["survived"],
    }
    print(f"  {clean_label}: target={target:+.2f} -> achieved={steady:+.3f} (survived={ep['survived']})")

  print("=== [3/5] 4-Directional Pelvis External Impulse Push Sweep (0.20s Duration @ t=2.0s) ===")
  directions = {
    "Left (+Fy)": np.array([0.0, 1.0, 0.0]),
    "Right (-Fy)": np.array([0.0, -1.0, 0.0]),
    "Forward (+Fx)": np.array([1.0, 0.0, 0.0]),
    "Backward (-Fx)": np.array([-1.0, 0.0, 0.0]),
  }
  magnitudes = [80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600]
  push_sweep = {}
  showcase_lat_trace = None

  for d_name, unit_vec in directions.items():
    max_ok_f = 0
    best_ep = None
    per_force = {}
    for f_n in magnitudes:
      ep = run_episode(
        mj_model,
        ctrl,
        duration_s=6.0,
        cmd_fn=lambda t: np.array([0.50, 0.0, 0.0], dtype=np.float32),
        push_fn=lambda t, fv=unit_vec * f_n: fv if 2.00 <= t < 2.20 else np.zeros(3),
        noisy=True,
      )
      per_force[str(f_n)] = {
        "survived": ep["survived"],
        "max_tilt_deg": ep["max_tilt_deg"],
        "fall_time_s": ep["fall_time_s"],
      }
      if ep["survived"]:
        max_ok_f = f_n
        best_ep = ep
    push_sweep[d_name] = {
      "max_survivable_force_N": max_ok_f,
      "max_survivable_impulse_Ns": round(max_ok_f * 0.20, 2),
      "equivalent_delta_v_ms": round(max_ok_f * 0.20 / 33.34, 3),
      "peak_tilt_at_limit_deg": best_ep["max_tilt_deg"] if best_ep else None,
      "sweep": per_force,
    }
    if d_name == "Left (+Fy)" and best_ep is not None:
      # Pick ~85% of limit (or max_ok_f) for clean recovery trace plot
      showcase_lat_trace = {**best_ep["trace"], "force_N": max_ok_f}
    print(
      f"  {d_name:15s}: Max Survivable Push = {max_ok_f:3d} N "
      f"({max_ok_f * 0.20:4.1f} N·s, Δv={max_ok_f * 0.20 / 33.34:.2f} m/s)"
    )

  print("=== [4/5] Out-of-Domain Black-Ice Friction Sweep (Training Range was [0.30, 1.20]) ===")
  ice_mus = [0.60, 0.35, 0.25, 0.18, 0.12, 0.08]
  ice_res = {}
  for mu in ice_mus:
    ep = run_episode(
      mj_model,
      ctrl,
      duration_s=6.0,
      cmd_fn=lambda t: np.array([0.60, 0.0, 0.0], dtype=np.float32),
      friction_fn=lambda t, m_val=mu: m_val if t >= 1.5 else 0.60,
      noisy=True,
    )
    steady_vx = float(np.mean(ep["trace"]["vx"][-50:])) if ep["survived"] else 0.0
    ice_res[f"{mu:.2f}"] = {
      "survived": ep["survived"],
      "steady_vx": round(steady_vx, 3),
      "max_tilt_deg": ep["max_tilt_deg"],
      "fall_time_s": ep["fall_time_s"],
    }
    print(
      f"  mu={mu:.2f}: survived={ep['survived']}, steady_vx={steady_vx:+.3f} m/s, "
      f"max_tilt={ep['max_tilt_deg']:.1f} deg"
    )

  args.out_dir.mkdir(parents=True, exist_ok=True)
  out_png = args.out_dir / "sim2sim_stress_benchmark.png"
  plot_sim2sim_results(
    {k.replace("\n", " "): v for k, v in omni_res.items()},
    push_sweep,
    showcase_lat_trace,
    ice_res,
    out_png,
  )

  print("=== [5/5] Recording 10s Sim-to-Sim Push-Recovery & Black-Ice Showcase GIF ===")
  lat_demo_f = min(260.0, max(120.0, round(push_sweep["Left (+Fy)"]["max_survivable_force_N"] * 0.75)))
  back_demo_f = min(260.0, max(120.0, round(push_sweep["Backward (-Fx)"]["max_survivable_force_N"] * 0.75)))
  out_gif = args.gif_dir / "sim2sim_push_ice_recovery.gif"
  out_mp4 = args.gif_dir / "sim2sim_push_ice_recovery.mp4"
  record_sim2sim_gif(mj_model, ctrl, lat_demo_f, back_demo_f, out_gif, out_mp4)

  report = {
    "physics_engine": "Standard CPU C-MuJoCo (Newton solver, 500 Hz / dt=0.002s, 10x decimation -> 50 Hz ONNX)",
    "pytorch_imported": "torch" in sys.modules,
    "actuator_mapping_ablation": {
      "unmapped_direct_ctrl": {
        "survived": unmapped_ep["survived"],
        "fall_time_s": unmapped_ep["fall_time_s"],
        "max_tilt_deg": unmapped_ep["max_tilt_deg"],
      },
      "onnx_metadata_mapped": {
        "survived": mapped_ep["survived"],
        "max_tilt_deg": mapped_ep["max_tilt_deg"],
      },
    },
    "cross_solver_omnidirectional": {k.replace("\n", " "): v for k, v in omni_res.items()},
    "pelvis_impulse_push_sweep_0p2s": push_sweep,
    "black_ice_friction_extrapolation": ice_res,
    "showcase_gif": str(out_gif.relative_to(repo_root)),
    "showcase_gif_mb": round(out_gif.stat().st_size / (1024 * 1024), 2),
  }
  (args.out_dir / "sim2sim_report.json").write_text(json.dumps(report, indent=2) + "\n")
  print("=== SIM-TO-SIM STRESS SUITE COMPLETE ===")
  print(json.dumps({k: v for k, v in report.items() if k != "pelvis_impulse_push_sweep_0p2s"}, indent=2))


if __name__ == "__main__":
  main()
