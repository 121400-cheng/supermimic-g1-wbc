"""Substep timing for the G1 500 Hz plant and 50 Hz policy.

The 2 ms switch acts on joint targets, never on PD feedback or torque. IMU
and joint feedback come from the very same pre-integration qpos/qvel. The
latencies here are stress assumptions, not measurements of a physical G1.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch

TICKS = 10
DT = .002
DRAW_COUNT = 4 * 7 * 7


def delay_ticks(draw, mode):
    """Same 10 ms mean total latency in both arms, fixed for an episode."""
    if mode == "step":
        return torch.zeros_like(draw), (draw % 2) * TICKS
    if mode != "tick":
        raise ValueError("Expected step or tick transport")
    group, pair = draw % 4, draw // 4
    fixed = 4 * group
    return (torch.where(group < 2, fixed, pair // 7),
            torch.where(group < 2, fixed, pair % 7))


def targets_by_tick(previous, current, arrival):
    """Input N x 29, output 10 x N x 29. Tick zero is the policy tick."""
    index = torch.arange(TICKS, device=current.device)[:, None]
    return torch.where((index >= arrival)[..., None], current[None], previous[None])


def gravity(quat):
    """-R[2,:] for MuJoCo free-joint unit quaternions (w,x,y,z)."""
    w, x, y, z = quat.unbind(-1)
    return torch.stack((2*(w*y - x*z), -2*(y*z + w*x), 2*(x*x+y*y) - 1), dim=-1)


def heading_trace(g, gyro, initial_yaw):
    """Match HeadingHold at each of the 11 boundaries of one 20 ms interval.

    Physical state history starts at t=0. Repeating the first timestamp
    while waiting for the first packet adds no rotation. Select the delayed
    sample *after* integrating at 500 Hz, never integrate padded history.
    """
    c2 = g[..., 1].square() + g[..., 2].square()
    valid = c2 > .25
    rate = -(g[..., 1]*gyro[..., 1] + g[..., 2]*gyro[..., 2]) / c2.clamp_min(.25)
    delta = torch.where(valid[1:] & valid[:-1], (rate[1:]+rate[:-1])*(DT/2), 0.)
    path = torch.cat([initial_yaw[None], initial_yaw[None] + delta.cumsum(0)], dim=0)
    # At large pitch, the controller clears both the yaw and the last rate.
    index = torch.arange(len(path), device=g.device)[:, None]
    last_invalid = torch.where(valid, 0, index+1).cummax(0).values
    return path - torch.where(last_invalid > 0, path.gather(0, (last_invalid-1).clamp_min(0)), 0.)


def sample_state(q, v, sensor_ticks, yaw, joint_origin):
    """G1 free joint plus 29 consecutive joints. Joint origin includes sensor bias."""
    g = gravity(q[..., 3:7])
    gyro = v[..., 3:6]
    track = heading_trace(g, gyro, yaw)
    t = TICKS - sensor_ticks
    rows = torch.arange(len(t), device=t.device)
    idx = (t, rows)
    obs = torch.cat([g[idx], gyro[idx], q[idx][:, 7:] - joint_origin, v[idx][:, 6:]], -1)
    wz = (-1.6 * track[idx]).clamp(-.85, .85)
    return obs, wz, track[-1]


def configure_transport(cfg, mode):
    """Use mjlab's native per-physics-step action interface. No simulator patch."""
    from mjlab.envs.mdp.actions import JointPositionActionCfg, JointPositionAction

    if len(cfg.actions) != 1 or cfg.decimation != TICKS or cfg.sim.mujoco.timestep != DT:
        raise ValueError("Expected one position action, 10 x 2 ms steps")

    @dataclass(kw_only=True)
    class TimedCfg(JointPositionActionCfg):
        def build(self, env):
            return TimedPosition(self, env)

    class TimedPosition(JointPositionAction):
        def __init__(self, term, env):
            super().__init__(term, env)
            data = self._entity.data
            layout = data.indexing
            for ids, expected in ((self.target_ids, range(29)), (layout.joint_q_adr, range(7,36)),
                                  (layout.joint_v_adr, range(6,35)), (layout.free_joint_q_adr, range(7)),
                                  (layout.free_joint_v_adr, range(6))):
                if ids.tolist() != list(expected):
                    raise ValueError("Unsupported G1 joint order for substep timing")
            if (term.clip is not None or not term.use_default_offset
                    or data.default_joint_vel.count_nonzero().item() != 0):
                raise ValueError("Unexpected G1 actuator metadata")
            self.sensor = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.arrival = torch.zeros_like(self.sensor)
            self.yaw = torch.zeros_like(self.sensor, dtype=torch.float32)
            self.previous = self.offset.clone()
            self.q = self.previous.new_empty((TICKS+1, self.num_envs, 36))
            self.v = self.previous.new_empty((TICKS+1, self.num_envs, 35))
            self.index = TICKS
            self.histogram = torch.zeros(7*11, dtype=torch.long, device=self.device)
            self.samples = 0
            self.servo = None

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            if self.servo is not None:
                self.servo.reset(ids, self.offset-self._entity.data.encoder_bias)
            self.previous[ids] = self.offset[ids]
            self.yaw[ids] = 0
            draws = torch.randint(DRAW_COUNT, self.sensor[ids].shape, device=self.device)
            self.sensor[ids], self.arrival[ids] = delay_ticks(draws, mode)

        def process_actions(self, actions):
            if self.index != TICKS:
                raise RuntimeError("Incomplete substep sequence")
            super().process_actions(actions)
            # Retain the native position actuator's encoder bias convention.
            self.targets = targets_by_tick(self.previous, self._processed_actions, self.arrival)
            self.targets -= self._entity.data.encoder_bias[None]
            self.previous.copy_(self._processed_actions)
            self.index = 0
            self.histogram.scatter_add_(0, self.sensor*11+self.arrival, torch.ones_like(self.sensor))
            self.samples += self.num_envs
            if self.servo is not None:
                self.servo.account()

        def snapshot(self):
            raw = self._entity.data.data
            self.q[self.index].copy_(raw.qpos)
            self.v[self.index].copy_(raw.qvel)

        def apply_actions(self):
            self.snapshot()
            target = self.targets[self.index]
            if self.servo is not None:
                target = self.servo.apply(target)
            self._entity.set_joint_position_target(target, joint_ids=self.target_ids)
            self.index += 1

        def feedback(self, next_obs):
            if self.index != TICKS:
                raise RuntimeError("Wrong policy/physics ratio")
            self.snapshot()
            origin = self._entity.data.default_joint_pos - self._entity.data.encoder_bias
            obs, wz, self.yaw = sample_state(self.q, self.v, self.sensor, self.yaw, origin)
            if self.samples == self.num_envs:
                # G1 gyro must be coincident and aligned with the free joint.
                now, _, _ = sample_state(self.q, self.v, torch.zeros_like(self.sensor), self.yaw, origin)
                self.max_state_error = (now-next_obs[:, :64]).abs().max().item()
                if not self.max_state_error <= 2e-5:
                    raise RuntimeError(f"Physics/observation mismatch {self.max_state_error}")
            next_obs[:, :64] = obs
            return wz

    key, original = next(iter(cfg.actions.items()))
    if type(original) is not JointPositionActionCfg:
        raise ValueError("Expected the standard joint position action")
    cfg.actions[key] = TimedCfg(**{f.name:getattr(original, f.name) for f in fields(original) if f.init})
