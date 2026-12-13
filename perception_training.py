"""Train-time sensor impairments and contact metrics for 50 Hz perceptive PPO."""

from __future__ import annotations

import torch


def valid_rays(distances: torch.Tensor) -> torch.Tensor:
  return torch.isfinite(distances) & (distances > 0.0) & (distances < 3.5)


class CausalScan:
  """Filter each ray before frame transport. Unknown cells never become artificial pits."""

  def __init__(self, n: int, device):
    self.last = torch.zeros((n, 63), device=device)
    self.age = torch.full((n, 63), 3, dtype=torch.int32, device=device)
    self.prev = torch.zeros_like(self.last)
    self.older = torch.zeros_like(self.last)
    self.delay = torch.zeros((n, 1), dtype=torch.long, device=device)
    self.ticks_left = torch.zeros_like(self.delay)
    self.patch = torch.zeros_like(self.last, dtype=torch.bool)
    cells = torch.arange(63, device=device).view(1, 63)
    self.row, self.col = cells // 9, cells % 9

  def reset(self, ids: torch.Tensor, *, fixed_delay: int | None = None) -> None:
    if fixed_delay is not None and fixed_delay not in (0, 1, 2):
      raise ValueError("Expected scan delay of 0, 1 or 2 steps")
    self.last[ids] = 0
    self.age[ids] = 3
    self.prev[ids] = 0
    self.older[ids] = 0
    self.ticks_left[ids] = 0
    self.patch[ids] = False
    self.delay[ids] = (
      torch.randint(0, 3, (len(ids), 1), device=self.last.device) if fixed_delay is None else fixed_delay
    )

  def push(self, height: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    valid = valid & torch.isfinite(height)
    self.last = torch.where(valid, height.clamp(-0.60, 0.50), self.last)
    self.age = torch.where(valid, 0, (self.age + 1).clamp_max(3))
    # Two previous 20 ms samples may bridge an outage. Never refresh age on a miss.
    filled = torch.where(self.age <= 2, self.last, 0.0)
    received = torch.where(self.delay == 0, filled, torch.where(self.delay == 1, self.prev, self.older))
    self.older, self.prev = self.prev, filled
    return received

  def corrupt(self, clean: torch.Tensor, valid: torch.Tensor, *, dropout=0.05, occlusion=0.08) -> torch.Tensor:
    """1.5 cm noise, independent misses and a persistent 3x3 occlusion for 3–7 frames."""
    start, y, x, duration = torch.rand((4, len(clean), 1), device=clean.device).unbind(0)
    begin = (self.ticks_left == 0) & (start < occlusion)
    patch = ((self.row - (5 * y).long() - 1).abs() <= 1) & ((self.col - (7 * x).long() - 1).abs() <= 1)
    self.patch = torch.where(begin, patch, self.patch)
    self.ticks_left = torch.where(begin, 3 + (duration * 5).long(), self.ticks_left)
    blocked = self.patch & (self.ticks_left > 0)
    self.ticks_left = (self.ticks_left - 1).clamp_min(0)
    observed = valid & ~blocked & (torch.rand_like(clean) >= dropout)
    return self.push(clean + 0.015 * torch.randn_like(clean), observed)


class FootSupport:
  """Use terrain net force in the reward only. All counters run at the policy rate."""

  def __init__(self, n: int, device):
    self.air_steps = torch.zeros((n, 2), dtype=torch.int32, device=device)
    self.has_loaded = torch.zeros((n, 2), dtype=torch.bool, device=device)

  def reset(self, ids: torch.Tensor):
    self.air_steps[ids] = 0
    self.has_loaded[ids] = False

  def observe(self, force, velocity, ankle_z):
    # MuJoCo reports force from the primary (foot) to secondary (terrain).
    # A standing G1 gives roughly -170 N per foot along z in this configuration.
    fz = (-force[..., 2]).clamp_min(0)
    loaded = fz > 20
    side = force[..., :2].norm(dim=-1) > 80 + 1.2 * fz
    touchdown = loaded & self.has_loaded & (self.air_steps >= 3)
    slip_speed = velocity[..., :2].norm(dim=-1)
    failed_landing = touchdown & ((slip_speed > 0.45) | (velocity[..., 2].abs() > 0.85) | side)
    self.has_loaded |= loaded
    self.air_steps = torch.where(loaded, 0, self.air_steps + 1)
    # A swinging foot dipping >20 cm below a still supported opposite foot.
    missed = (~loaded) & loaded.flip(1) & ((ankle_z.flip(1) - ankle_z) > 0.20)
    slip = loaded * (slip_speed - 0.15).clamp(0, 1.0)
    penalty = (
      0.60 * slip + 1.0 * side.float() + 1.5 * missed.float() + 1.2 * failed_landing.float()
    ).sum(1)
    return penalty, {
      "loaded": loaded, "side": side, "missed": missed, "touchdown": touchdown,
      "unstable_touchdown": failed_landing, "slip_speed": loaded * slip_speed,
    }
