"""Episode boundaries for on-policy rollouts with manual, per-environment resets."""

from __future__ import annotations

import torch


def delayed_action(
  action: torch.Tensor, previous: torch.Tensor, older: torch.Tensor, delay_steps: torch.Tensor
) -> torch.Tensor:
  """Select from the current episode's 0, 1 or 2 step action queue."""
  delay = delay_steps.unsqueeze(-1)
  return torch.where(delay == 0, action, torch.where(delay == 1, previous, older))


def advance_history(
  history: torch.Tensor,
  next_obs: torch.Tensor,
  action: torch.Tensor,
  previous: torch.Tensor,
  reset_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Advance history and raw action delays, warm-starting only freshly reset rows.

  next_obs must already contain the new initial state for reset_ids. Its last
  action field from the simulator may include bus delay. Policy history always
  carries the preceding *issued* action, zero at the start of each episode.
  """
  p1, p2 = action.clone(), previous.clone()
  if reset_ids.numel():
    p1[reset_ids] = 0
    p2[reset_ids] = 0
  updated = torch.roll(history, shifts=-1, dims=1)
  updated[:, -1] = next_obs
  updated[:, -1, -action.shape[-1]:] = p1
  if reset_ids.numel():
    updated[reset_ids] = updated[reset_ids, -1:].expand(-1, history.shape[1], -1)
  return updated, p1, p2


def compute_gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  last_value: torch.Tensor,
  terminated: torch.Tensor,
  truncated: torch.Tensor,
  timeout_values: torch.Tensor,
  *,
  gamma: float = 0.99,
  lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Unnormalized advantages and returns for [time, env] rollout buffers.

  Both kinds of episode boundary stop the advantage recursion. A timeout alone
  bootstraps from its pre-reset terminal observation. A true terminal condition
  takes precedence when both flags were raised on the same step.
  """
  adv = torch.empty_like(rewards)
  tail = torch.zeros_like(last_value)
  next_value = last_value
  for t in reversed(range(len(rewards))):
    bootstrap = torch.where(truncated[t], timeout_values[t], next_value)
    bootstrap = torch.where(terminated[t], 0.0, bootstrap)
    delta = rewards[t] + gamma * bootstrap - values[t]
    tail = delta + gamma * lam * torch.where(terminated[t] | truncated[t], 0.0, tail)
    adv[t] = tail
    next_value = values[t]
  return adv, adv + values
