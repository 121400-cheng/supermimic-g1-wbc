"""Shared PyTorch policy math and term-major ONNX adapters for the 4D controllers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


def encode_cmd4d(base: nn.Module, cmd_4d: torch.Tensor, history_flat: torch.Tensor) -> torch.Tensor:
  """Encode commands and already-normalized history. Bound the latent before residuals."""
  cmd_n = (cmd_4d - base.cmd_offset) / base.cmd_scale
  return torch.tanh(base.loco4d_encoder(torch.cat([cmd_n, history_flat], dim=-1)))


def compute_terrain_gate(h_scan: torch.Tensor) -> torch.Tensor:
  """Preserve the original adapter's gate for checkpoints trained with it."""
  max_dev = h_scan.abs().amax(dim=-1, keepdim=True)
  return ((max_dev - 0.03) / 0.04).clamp(0.0, 1.0)


def gap_route(h_scan: torch.Tensor) -> torch.Tensor:
  """Two distinct columns must show a deep opening and a deck across the central strip."""
  central = h_scan.reshape(-1, 7, 9)[:, 1:6]
  deep = (central < -0.38).float().sum(dim=1).amax(dim=1, keepdim=True)
  deck = (central > -0.18).float().sum(dim=1).amax(dim=1, keepdim=True)
  return (deep >= 3) & (deck >= 3)


RESIDUAL_LAYERS = ("scan_trunk", "delta_z_head", "delta_act_head")


def add_fallback(actor: nn.Module, reference: dict[str, torch.Tensor]) -> None:
  """Register only frozen adapter layers. Refuse to share unlike backbones."""
  if hasattr(actor, "fallback"):
    raise ValueError("Fallback is already attached")
  state = actor.state_dict()
  if state.keys() != reference.keys() or any(
      not torch.equal(v, reference[k]) for k, v in state.items() if k.startswith("base.")):
    raise ValueError("Stride experts require identical backbone and observation statistics")
  frozen = nn.Module()
  for name in RESIDUAL_LAYERS:
    frozen.add_module(name, copy.deepcopy(getattr(actor, name)))
  frozen.load_state_dict({k: reference[k] for k in frozen.state_dict()}, strict=True)
  actor.add_module("fallback", frozen.eval().requires_grad_(False))


def load_perceptive_state(actor: nn.Module, state: dict[str, torch.Tensor]) -> None:
  """Restore legacy single-adapter and routed checkpoints with strict key validation."""
  if any(k.startswith("fallback.") for k in state):
    add_fallback(actor, actor.state_dict())
  actor.load_state_dict(state, strict=True)


def perceptive_mean_action(
  base: nn.Module,
  adapter: nn.Module,
  hist: torch.Tensor,
  cmd_4d: torch.Tensor,
  h_scan: torch.Tensor,
) -> torch.Tensor:
  """Shared deterministic forward for PPO and ONNX, including both residual heads."""
  hist_n = base.obs_normalizer(hist)
  hist_flat = hist_n.flatten(start_dim=1)
  z_base = encode_cmd4d(base, cmd_4d, hist_flat)
  gate = compute_terrain_gate(h_scan)
  inputs = torch.cat([h_scan, cmd_4d, hist_n[:, -1, :]], dim=-1)
  feat = adapter.scan_trunk(inputs)
  dz, da = adapter.delta_z_head(feat), adapter.delta_act_head(feat)
  if hasattr(adapter, "fallback"):
    selected = gap_route(h_scan)
    other = adapter.fallback
    ref = other.scan_trunk(inputs)
    dz = torch.where(selected, dz, other.delta_z_head(ref))
    da = torch.where(selected, da, other.delta_act_head(ref))
  delta_z = gate * dz
  delta_act = gate * (2.5 * torch.tanh(da))
  return base.decoder(torch.cat([z_base + delta_z, hist_flat], dim=-1)) + delta_act


class Loco4DDeployOnnx(nn.Module):
  """Export only the velocity path. The copied normalizer includes the training clamp."""

  def __init__(self, actor: nn.Module, term_widths: list[int]):
    super().__init__()
    if not term_widths or min(term_widths) <= 0 or sum(term_widths) != actor.obs_dim:
      raise ValueError("Term widths must be positive and cover one frame of actor observations")
    self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
    self.loco4d_encoder = copy.deepcopy(actor.loco4d_encoder)
    self.decoder = copy.deepcopy(actor.decoder)
    self.register_buffer("cmd_offset", actor.cmd_offset.clone())
    self.register_buffer("cmd_scale", actor.cmd_scale.clone())
    self.history_length = actor.history_length
    self.hist_size = actor.history_length * actor.obs_dim
    self.term_widths = tuple(term_widths)
    self.input_size = self.hist_size + 4

  def _history(self, obs: torch.Tensor) -> torch.Tensor:
    # Each term in the deployment vector contains all time steps for that term.
    chunks = []
    offset = 0
    for width in self.term_widths:
      end = offset + self.history_length * width
      chunks.append(obs[:, offset:end].reshape(obs.shape[0], self.history_length, width))
      offset = end
    return torch.cat(chunks, dim=-1)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    hist_flat = self.obs_normalizer(self._history(obs)).flatten(start_dim=1)
    z = encode_cmd4d(self, obs[:, self.hist_size :], hist_flat)
    return self.decoder(torch.cat([z, hist_flat], dim=-1))


class PerceptiveDeployOnnx(Loco4DDeployOnnx):
  """Append a scan to the same term-major history and four-command input."""

  def __init__(self, actor: nn.Module, term_widths: list[int]):
    super().__init__(actor.base, term_widths)
    self.scan_trunk = copy.deepcopy(actor.scan_trunk)
    self.delta_z_head = copy.deepcopy(actor.delta_z_head)
    self.delta_act_head = copy.deepcopy(actor.delta_act_head)
    if hasattr(actor, "fallback"):
      self.fallback = copy.deepcopy(actor.fallback)
    self.input_size += actor.scan_dim

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    cmd = obs[:, self.hist_size : self.hist_size + 4]
    scan = obs[:, self.hist_size + 4 :]
    return perceptive_mean_action(self, self, self._history(obs), cmd, scan)
