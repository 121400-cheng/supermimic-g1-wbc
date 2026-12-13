"""CPU-only regression tests for PPO episode isolation."""

import torch

from rollout_boundary import advance_history, compute_gae, delayed_action


def test_mixed_partial_reset_flushes_both_delays_and_preserves_active_rows():
  history = torch.arange(3 * 10 * 93).reshape(3, 10, 93).float()
  obs = torch.full((3, 93), 7.0)
  action = torch.full((3, 29), 3.0)
  previous = torch.full_like(action, 2.0)
  ids = torch.tensor([0, 2])
  updated, p1, p2 = advance_history(history, obs, action, previous, ids)
  assert not updated[ids, :, -29:].any()
  assert (updated[ids, :, :-29] == 7.0).all()
  torch.testing.assert_close(updated[1, :-1], history[1, 1:])
  torch.testing.assert_close(updated[1, -1, -29:], action[1])
  assert (action == 3.0).all() and (previous == 2.0).all() and (obs == 7.0).all()
  fresh = torch.full_like(action, 4.0)
  sent = delayed_action(fresh, p1, p2, torch.tensor([1, 0, 2]))
  assert not sent[ids].any() and (sent[1] == 4.0).all()
  _, p1, p2 = advance_history(updated, obs, fresh, p1, ids[:0])
  sent = delayed_action(action, p1, p2, torch.tensor([1, 2, 2]))
  assert sent[:, 0].tolist() == [4.0, 3.0, 0.0]


def test_true_terminal_timeout_and_simultaneous_boundaries_block_next_episode():
  # The first three columns end on t=1. The fourth spans the rollout cutoff.
  rewards = torch.tensor([[1.0] * 4, [2.0] * 4, [100.0] * 4])
  values = torch.tensor([[3.0] * 4, [4.0] * 4, [5.0] * 4])
  term = torch.zeros_like(rewards, dtype=torch.bool)
  trunc = torch.zeros_like(term)
  term[1, [0, 2]] = True
  trunc[1, [1, 2]] = True
  timeout = torch.full_like(values, torch.nan)
  timeout[1, 1] = 8.0
  last = torch.full((4,), 6.0)
  adv, ret = compute_gae(rewards, values, last, term, trunc, timeout, gamma=0.5, lam=0.5)
  torch.testing.assert_close(ret[2], torch.tensor([103.0] * 4))
  torch.testing.assert_close(ret[1], torch.tensor([2.0, 6.0, 2.0, 29.0]))
  torch.testing.assert_close(adv[0], torch.tensor([-0.5, 0.5, -0.5, 6.25]))
  rewards[2, :3] += 1e4
  values[2, :3] -= 1e3
  changed, _ = compute_gae(rewards, values, last, term, trunc, timeout, gamma=0.5, lam=0.5)
  torch.testing.assert_close(changed[:2], adv[:2])


def test_timeout_on_last_step_ignores_post_reset_value():
  rewards = torch.tensor([[2.0, 2.0]])
  values = torch.tensor([[3.0, 3.0]])
  term = torch.tensor([[False, True]])
  trunc = torch.tensor([[True, False]])
  timeout = torch.tensor([[4.0, 0.0]])
  _, ret = compute_gae(rewards, values, torch.tensor([999.0, 999.0]), term, trunc, timeout)
  torch.testing.assert_close(ret, torch.tensor([[5.96, 2.0]]))
