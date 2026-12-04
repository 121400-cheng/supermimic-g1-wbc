"""Shared 500Hz C-MuJoCo + ONNXRuntime Deployment & Stress-Testing Utilities.

Eliminates duplicate actuator/joint permutation mapping, sensor history ring-buffers,
FIFO hardware bus-latency queues, procedural C-MuJoCo obstacle scenes (overhead low
gate, 6-step staircases, discrete curbs, steep ramps, 4-zone blind gauntlet), and
split-screen HUD GIF/MP4 rendering across evaluation scripts.
"""

from __future__ import annotations

import collections
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from PIL import Image, ImageDraw, ImageFont

import supermimic.tasks  # noqa: F401

G1_ANKLE_SOLE_OFFSET = 0.0383


class OnnxG1DeployHarness:
  """Zero-PyTorch 500Hz C-MuJoCo + ONNXRuntime closed-loop deployment harness."""

  def __init__(self, mj_model: mujoco.MjModel, onnx_path: str | Path):
    self.model = mj_model
    self.onnx_path = Path(onnx_path)

    proto = onnx.load(str(self.onnx_path))
    meta = {p.key: p.value for p in proto.metadata_props}
    self.joint_names = [s.strip() for s in meta["joint_names"].split(",")]
    self.default_jpos = np.array(
      [float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32
    )
    self.action_scale = np.array(
      [float(x) for x in meta["action_scale"].split(",")], dtype=np.float32
    )
    self.sess = ort.InferenceSession(
      str(self.onnx_path), providers=["CPUExecutionProvider"]
    )
    self.input_dim = int(self.sess.get_inputs()[0].shape[1])
    self.cmd_dim = self.input_dim - 930

    act_map = {mj_model.actuator(i).name.split("/")[-1]: i for i in range(mj_model.nu)}
    jnt_map = {mj_model.joint(i).name.split("/")[-1]: i for i in range(1, mj_model.njnt)}
    self.qpos_idx = np.array(
      [int(mj_model.jnt_qposadr[jnt_map[n]]) for n in self.joint_names], dtype=np.int32
    )
    self.qvel_idx = np.array(
      [int(mj_model.jnt_dofadr[jnt_map[n]]) for n in self.joint_names], dtype=np.int32
    )
    self.ctrl_idx = np.array([act_map[n] for n in self.joint_names], dtype=np.int32)

    self.pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
    self.torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/torso_link")
    self.la_id = mujoco.mj_name2id(
      mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/left_ankle_roll_link"
    )
    self.ra_id = mujoco.mj_name2id(
      mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/right_ankle_roll_link"
    )
    imu_sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
    self.imu_adr = int(mj_model.sensor_adr[imu_sid])

  def rollout(
    self,
    duration_s: float,
    cmd_fn,
    delay_ms: int = 0,
    noisy: bool = False,
    heading_hold: bool = False,
    seed: int = 11,
    record_frames: bool = False,
    frame_size: tuple[int, int] = (480, 432),
  ) -> tuple[dict, list[dict]]:
    """Run closed-loop 50Hz control over 500Hz C-MuJoCo with optional FIFO bus delay."""
    assert delay_ms % 2 == 0, "delay_ms must be a multiple of 2ms (500Hz substep)"
    delay_sub = delay_ms // 2
    sens_delay = delay_sub // 2
    act_delay = delay_sub - sens_delay

    m = self.model
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.76]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[self.qpos_idx] = self.default_jpos
    init_ctrl = np.zeros(m.nu, dtype=np.float64)
    init_ctrl[self.ctrl_idx] = self.default_jpos
    d.ctrl[:] = init_ctrl
    mujoco.mj_forward(m, d)

    rng = np.random.default_rng(seed) if noisy else None

    def read_sensors():
      rot = d.xmat[self.pelvis_id].reshape(3, 3)
      pg = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
      av = d.sensordata[self.imu_adr : self.imu_adr + 3].astype(np.float32)
      jp = d.qpos[self.qpos_idx].astype(np.float32) - self.default_jpos
      jv = d.qvel[self.qvel_idx].astype(np.float32)
      if rng is not None:
        pg = pg + rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
        av = av + rng.uniform(-0.15, 0.15, size=3).astype(np.float32)
        jp = jp + rng.uniform(-0.008, 0.008, size=29).astype(np.float32)
        jv = jv + rng.uniform(-0.35, 0.35, size=29).astype(np.float32)
      return (pg, av, jp, jv)

    s0 = read_sensors()
    sens_fifo = collections.deque([s0] * (sens_delay + 1), maxlen=sens_delay + 1)
    ctrl_fifo = collections.deque(
      [init_ctrl.copy() for _ in range(act_delay + 1)], maxlen=act_delay + 1
    )

    buf_g = np.repeat(s0[0][None, :], 10, axis=0)
    buf_w = np.repeat(s0[1][None, :], 10, axis=0)
    buf_jp = np.repeat(s0[2][None, :], 10, axis=0)
    buf_jv = np.repeat(s0[3][None, :], 10, axis=0)
    buf_a = np.zeros((10, 29), dtype=np.float32)
    last_a = np.zeros(29, dtype=np.float32)

    w_px, h_px = frame_size
    renderer = mujoco.Renderer(m, height=h_px, width=w_px) if record_frames else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.80
    cam.elevation = -15.0
    cam.azimuth = 120.0

    beam_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "overhead_crossbar")

    frames: list[dict] = []
    survived = True
    fall_t = duration_s
    max_x = 0.0
    max_z_st = 0.0
    beam_hits = 0
    powers, chatter, clearances_cm, h_errs_cm = [], [], [], []
    vxs, vys, wzs = [], [], []

    n_steps = int(round(duration_s / 0.02))
    for step in range(n_steps):
      t = step * 0.02
      x_cur = float(d.xpos[self.pelvis_id, 0])
      q = d.qpos[3:7]
      yaw = math.atan2(
        2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2)
      )

      cmd_arr = np.asarray(cmd_fn(t, x_cur), dtype=np.float32).copy()
      if heading_hold and abs(float(cmd_arr[2])) < 1e-4:
        cmd_arr[2] = float(np.clip(-1.6 * yaw, -0.85, 0.85))
      cmd_in = cmd_arr[: self.cmd_dim]

      g, w_imu, jp, jv = sens_fifo[0]
      buf_g = np.roll(buf_g, -1, 0); buf_g[-1] = g
      buf_w = np.roll(buf_w, -1, 0); buf_w[-1] = w_imu
      buf_jp = np.roll(buf_jp, -1, 0); buf_jp[-1] = jp
      buf_jv = np.roll(buf_jv, -1, 0); buf_jv[-1] = jv
      buf_a = np.roll(buf_a, -1, 0); buf_a[-1] = last_a

      obs = np.concatenate(
        [buf_g.reshape(-1), buf_w.reshape(-1), buf_jp.reshape(-1), buf_jv.reshape(-1), buf_a.reshape(-1), cmd_in]
      )[None, :]
      raw_a = self.sess.run(["actions"], {"obs": obs})[0][0].astype(np.float32)
      if step > 5:
        chatter.append(float(np.linalg.norm(raw_a - last_a)))
      last_a = raw_a.copy()

      q_sp = self.default_jpos + self.action_scale * raw_a
      new_ctrl = np.zeros(m.nu, dtype=np.float64)
      new_ctrl[self.ctrl_idx] = np.clip(
        q_sp, m.actuator_ctrlrange[self.ctrl_idx, 0], m.actuator_ctrlrange[self.ctrl_idx, 1]
      )

      step_pow = 0.0
      hit_beam = False
      for _ in range(10):
        ctrl_fifo.append(new_ctrl)
        d.ctrl[:] = ctrl_fifo[0]
        mujoco.mj_step(m, d)
        sens_fifo.append(read_sensors())
        tau = d.actuator_force[self.ctrl_idx]
        qd = d.qvel[self.qvel_idx]
        step_pow += float(np.sum(np.abs(tau * qd)))
        if beam_gid >= 0:
          for ci in range(d.ncon):
            con = d.contact[ci]
            if con.geom1 == beam_gid or con.geom2 == beam_gid:
              hit_beam = True
      if hit_beam:
        beam_hits += 1
      powers.append(step_pow / 10.0)

      z_p = float(d.xpos[self.pelvis_id, 2])
      z_sl = float(d.xpos[self.la_id, 2]) - G1_ANKLE_SOLE_OFFSET
      z_sr = float(d.xpos[self.ra_id, 2]) - G1_ANKLE_SOLE_OFFSET
      z_st = min(z_sl, z_sr)
      h_rel = z_p - z_st
      u_z = -float(d.xmat[self.pelvis_id].reshape(3, 3)[2, 2])

      c_y, s_y = math.cos(yaw), math.sin(yaw)
      vx_h = float(c_y * d.qvel[0] + s_y * d.qvel[1])
      vy_h = float(-s_y * d.qvel[0] + c_y * d.qvel[1])
      wz = float(d.sensordata[self.imu_adr + 2])
      vxs.append(vx_h); vys.append(vy_h); wzs.append(wz)

      if survived:
        max_x = max(max_x, float(d.xpos[self.pelvis_id, 0]))
        max_z_st = max(max_z_st, z_st)
        if step > 25:
          clearances_cm.append(abs(z_sl - z_sr) * 100.0)
          if len(cmd_arr) >= 4:
            h_errs_cm.append(abs(h_rel - float(cmd_arr[3])) * 100.0)

      if ((h_rel < 0.27) or ((1.0 + u_z) > 0.72)) and survived:
        survived = False
        fall_t = round(t, 2)
        if not record_frames:
          break

      if renderer is not None and step % 2 == 0:
        p_pos = d.xpos[self.pelvis_id]
        cam.lookat[:] = [p_pos[0] + 0.12, p_pos[1], max(0.72, z_st + 0.65)]
        renderer.update_scene(d, camera=cam)
        frames.append(
          {
            "rgb": renderer.render(),
            "t": round(t, 1),
            "x": round(float(d.xpos[self.pelvis_id, 0]), 2),
            "z_st": round(z_st, 2),
            "h_rel": round(h_rel, 2),
            "h_cmd": round(float(cmd_arr[3]) if len(cmd_arr) >= 4 else 0.74, 2),
            "power_W": round(float(np.mean(powers[-20:])), 1),
            "survived": survived,
          }
        )

    if renderer is not None:
      renderer.close()

    res = {
      "survived": survived,
      "fall_time_s": fall_t,
      "max_x_m": round(max_x, 2),
      "max_ground_z_m": round(max_z_st, 3),
      "beam_hits": beam_hits,
      "mean_mech_power_W": round(float(np.mean(powers[25:])) if len(powers) > 25 else float(np.mean(powers)), 2),
      "chattering_l2": round(float(np.mean(chatter)), 3) if chatter else 0.0,
      "p95_swing_clearance_cm": round(float(np.percentile(clearances_cm, 95)), 2) if clearances_cm else 0.0,
      "mean_h_rel_mae_cm": round(float(np.mean(h_errs_cm)), 2) if h_errs_cm else 0.0,
      "steady_vx": round(float(np.mean(vxs[-50:])), 4),
      "steady_vy": round(float(np.mean(vys[-50:])), 4),
      "steady_wz": round(float(np.mean(wzs[-50:])), 4),
    }
    return res, frames


def build_deploy_scene(mode: str = "flat", param: float = 0.0) -> mujoco.MjModel:
  """Unified 500Hz C-MuJoCo scene factory: `flat`, `gate`, `stairs`, `rubble`, `slope`, `unified_gauntlet`."""
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  spec = Scene(cfg.scene, device="cpu").spec
  wb = spec.worldbody

  if mode == "gate":
    gate = wb.add_body(name="low_clearance_gate", pos=[1.35, 0.0, 0.0])
    for side_name, y_pos in (("left_pillar", 0.68), ("right_pillar", -0.68)):
      gate.add_geom(
        name=side_name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, y_pos, 0.56],
        size=[0.04, 0.04, 0.56],
        rgba=[0.22, 0.25, 0.30, 1.0],
        contype=0,
        conaffinity=0,
      )
    gate.add_geom(
      name="overhead_crossbar",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 1.10],
      size=[0.16, 0.72, 0.045],
      rgba=[0.92, 0.22, 0.18, 0.96],
      contype=1,
      conaffinity=1,
    )
  elif mode == "stairs":
    sh = param
    run = 0.31
    x0 = 0.85
    for i in range(6):
      ht = (i + 1) * sh
      wb.add_geom(
        name=f"step_up_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x0 + i * run + run / 2, 0.0, ht / 2],
        size=[run / 2, 1.5, ht / 2],
        rgba=[0.28 + 0.06 * i, 0.46, 0.68, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
    plat_len = 1.05
    hp = 6 * sh
    wb.add_geom(
      name="plat_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x0 + 6 * run + plat_len / 2, 0.0, hp / 2],
      size=[plat_len / 2, 1.5, max(hp / 2, 0.005)],
      rgba=[0.76, 0.58, 0.28, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.85, 0.005, 0.0001],
    )
    for i in range(5):
      ht = (5 - i) * sh
      wb.add_geom(
        name=f"step_dn_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x0 + 6 * run + plat_len + i * run + run / 2, 0.0, ht / 2],
        size=[run / 2, 1.5, ht / 2],
        rgba=[0.28 + 0.05 * (5 - i), 0.46, 0.68, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
  elif mode == "rubble":
    h = param
    for i in range(10):
      hh = h if i % 2 == 0 else h * 0.68
      wb.add_geom(
        name=f"curb_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.85 + i * 0.39, 0.0, hh / 2],
        size=[0.115, 1.5, hh / 2],
        rgba=[0.64, 0.43, 0.32, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
  elif mode == "slope":
    ang = math.radians(param)
    ramp_len = 2.6
    th = 0.24
    x_s = 0.85
    cx = x_s + (ramp_len / 2) * math.cos(ang)
    cz = (ramp_len / 2) * math.sin(ang) - (th / 2) * math.cos(ang)
    q = [math.cos(-ang / 2), 0.0, math.sin(-ang / 2), 0.0]
    wb.add_geom(
      name="ramp_up",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, 0.0, cz],
      quat=q,
      size=[ramp_len / 2, 1.5, th / 2],
      rgba=[0.35, 0.62, 0.45, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )
    top_z = ramp_len * math.sin(ang)
    top_x = x_s + ramp_len * math.cos(ang)
    wb.add_geom(
      name="ramp_plat",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[top_x + 0.75, 0.0, top_z / 2],
      size=[0.75, 1.5, max(top_z / 2, 0.01)],
      rgba=[0.48, 0.68, 0.50, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )
  elif mode == "unified_gauntlet":
    # Zone 1 (x = 0.85 .. 1.75m): 5cm Rubble Curbs (Base trips at x=1.12m under 16ms delay!)
    for i, (xc, hh) in enumerate([(0.85, 0.050), (1.30, 0.050)]):
      wb.add_geom(
        name=f"ug_curb_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[xc, 0.0, hh / 2],
        size=[0.11, 1.35, hh / 2],
        rgba=[0.72, 0.44, 0.28, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.88, 0.005, 0.0001],
      )
    # Zone 2 (x = 1.95 .. 3.50m): 5-Step Staircase (sh = 0.050m -> z_top = 0.25m)
    sh = 0.050
    run = 0.31
    x_st = 1.95
    for i in range(5):
      ht = (i + 1) * sh
      wb.add_geom(
        name=f"ug_step_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_st + i * run + run / 2, 0.0, ht / 2],
        size=[run / 2, 1.35, ht / 2],
        rgba=[0.26 + 0.08 * i, 0.50, 0.74, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.88, 0.005, 0.0001],
      )
    # Zone 3 (x = 3.50 .. 4.90m): Summit Platform (z = +0.25m) WITH Solid Low-Clearance Gate (bottom = z_top + 1.075m)!
    h_sum = 5 * sh
    x_pl = x_st + 5 * run
    plat_w = 1.40
    wb.add_geom(
      name="ug_summit",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x_pl + plat_w / 2, 0.0, h_sum / 2],
      size=[plat_w / 2, 1.35, h_sum / 2],
      rgba=[0.82, 0.64, 0.25, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.88, 0.005, 0.0001],
    )
    gate_x = x_pl + 0.72
    for side_n, yp in (("ug_pil_l", 0.68), ("ug_pil_r", -0.68)):
      wb.add_geom(
        name=side_n,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[gate_x, yp, h_sum + 0.57],
        size=[0.04, 0.04, 0.57],
        rgba=[0.22, 0.25, 0.30, 1.0],
        contype=0,
        conaffinity=0,
      )
    wb.add_geom(
      name="overhead_crossbar",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[gate_x, 0.0, h_sum + 1.12],
      size=[0.15, 0.72, 0.045],
      rgba=[0.92, 0.22, 0.18, 0.96],
      contype=1,
      conaffinity=1,
    )
    # Zone 4 (x = 4.90 .. 6.20m): 12.5-deg Downhill Ramp back to z = 0.0m!
    x_dn = x_pl + plat_w
    ang_dn = math.radians(12.5)
    r_len = h_sum / math.sin(ang_dn)
    th = 0.20
    cx = x_dn + (r_len / 2) * math.cos(ang_dn)
    cz = h_sum - (r_len / 2) * math.sin(ang_dn) - (th / 2) * math.cos(ang_dn)
    q_dn = [math.cos(ang_dn / 2), 0.0, math.sin(ang_dn / 2), 0.0]
    wb.add_geom(
      name="ug_ramp_down",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, 0.0, cz],
      quat=q_dn,
      size=[r_len / 2, 1.35, th / 2],
      rgba=[0.34, 0.66, 0.48, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )

  m = spec.compile()
  m.opt.timestep = 0.002
  return m


def save_split_screen_gif(
  frames_left: list[dict],
  frames_right: list[dict],
  title_left: str,
  title_right: str,
  stage_fn,
  out_gif: Path,
  out_mp4: Path,
) -> float:
  """Render side-by-side comparison HUD video & optimized <10MB GIF."""
  font_h = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
  font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)

  combo = []
  for fl, fr in zip(frames_left, frames_right, strict=True):
    h_px, w_px = fl["rgb"].shape[:2]
    canvas = Image.new("RGBA", (w_px * 2, h_px), (10, 14, 22, 255))
    canvas.paste(Image.fromarray(fl["rgb"]), (0, 0))
    canvas.paste(Image.fromarray(fr["rgb"]), (w_px, 0))
    ov = Image.new("RGBA", (w_px * 2, h_px), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.line([(w_px, 0), (w_px, h_px)], fill=(255, 255, 255, 190), width=2)

    dr.rounded_rectangle([(10, 10), (w_px - 12, 98)], radius=8, fill=(28, 12, 16, 212), outline=(235, 90, 90, 195), width=1)
    dr.text((18, 15), title_left, font=font_h, fill=(255, 130, 130, 255))
    sl = "FALLEN / BLOCKED!" if not fl["survived"] else stage_fn(fl["x"])
    dr.text((18, 40), f"{sl}  |  x={fl['x']:4.2f}m  Pow={fl['power_W']:4.0f}W", font=font_b, fill=(255, 210, 190, 255))
    dr.text((18, 64), f"Ground z={fl['z_st']:+.2f}m  |  h_rel={fl['h_rel']:.2f}m (cmd {fl['h_cmd']:.2f}m)", font=font_b, fill=(215, 220, 230, 255))

    dr.rounded_rectangle([(w_px + 12, 10), (2 * w_px - 10, 98)], radius=8, fill=(12, 26, 20, 212), outline=(90, 235, 150, 195), width=1)
    dr.text((w_px + 20, 15), title_right, font=font_h, fill=(120, 250, 165, 255))
    sr = "FALLEN!" if not fr["survived"] else stage_fn(fr["x"])
    dr.text((w_px + 20, 40), f"{sr}  |  x={fr['x']:4.2f}m  Pow={fr['power_W']:4.0f}W", font=font_b, fill=(210, 255, 225, 255))
    dr.text((w_px + 20, 64), f"Ground z={fr['z_st']:+.2f}m  |  h_rel={fr['h_rel']:.2f}m (cmd {fr['h_cmd']:.2f}m)  t={fr['t']:4.1f}s", font=font_b, fill=(215, 220, 230, 255))

    combo.append(np.array(Image.alpha_composite(canvas, ov).convert("RGB")))

  out_gif.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(str(out_mp4), combo, fps=25, quality=8, macro_block_size=16)
  resized = [Image.fromarray(f).resize((608, 274), Image.Resampling.LANCZOS) for f in combo]
  pal = resized[min(120, len(resized) - 1)].quantize(colors=52, method=Image.Quantize.FASTOCTREE)
  qf = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in resized]
  qf[0].save(str(out_gif), save_all=True, append_images=qf[1:], duration=40, loop=0, optimize=True)
  return round(out_gif.stat().st_size / (1024 * 1024), 2)
