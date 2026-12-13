"""Causal 50 Hz scan preprocessing and privileged support signals."""

import torch

from perception_training import CausalScan, FootSupport, valid_rays


def test_missing_cells_age_without_refresh_and_real_depth_is_preserved():
  scan = CausalScan(1, "cpu")
  h = torch.zeros((1, 63))
  h[0, :4] = torch.tensor([-0.60, 0.15, torch.nan, torch.inf])
  valid = torch.ones_like(h, dtype=torch.bool)
  first = scan.push(h, valid)
  torch.testing.assert_close(first[0, :4], torch.tensor([-0.60, 0.15, 0.0, 0.0]))
  valid[:] = False
  for _ in range(2):
    torch.testing.assert_close(scan.push(h, valid), first)
  assert not scan.push(h, valid).any()
  assert valid_rays(torch.tensor([-1.0, 0.0, 1.4, 3.5, torch.nan])).tolist() == [False, False, True, False, False]


def test_transport_and_partial_episode_flush_are_causal():
  scan = CausalScan(3, "cpu")
  scan.delay[:, 0] = torch.arange(3)
  h = torch.full((3, 63), 0.125)
  valid = torch.ones_like(h, dtype=torch.bool)
  assert scan.push(h, valid)[:, 0].tolist() == [0.125, 0, 0]
  assert scan.push(h * 2, valid)[:, 0].tolist() == [0.25, 0.125, 0]
  scan.reset(torch.tensor([1]), fixed_delay=1)
  assert scan.push(h * 3, ~valid)[:, 0].tolist() == [0.25, 0, 0.125]
  assert scan.push(h * 4, ~valid)[:, 0].tolist() == [0.25, 0, 0.25]


def test_occlusion_persists_and_expires_without_pit_sentinel():
  scan = CausalScan(4, "cpu")
  clean = torch.full((4, 63), 0.15)
  valid = torch.ones_like(clean, dtype=torch.bool)
  first = scan.corrupt(clean, valid, dropout=0, occlusion=1)
  assert ((first == 0).sum(1) == 9).all()
  for _ in range(2):
    masked = scan.corrupt(clean, valid, dropout=0, occlusion=0)
    assert torch.equal(first == 0, masked == 0)
  for _ in range(5):
    last = scan.corrupt(clean, valid, dropout=0, occlusion=0)
  assert (last > 0).all()
  scan.reset(torch.tensor([0, 1]), fixed_delay=0)
  assert not scan.ticks_left[:2].any()
  assert not scan.patch[:2].any()


def test_support_requires_vertical_load_and_a_completed_swing():
  support = FootSupport(2, "cpu")
  f = torch.zeros(2, 2, 3)
  vel = torch.zeros_like(f)
  z = torch.zeros(2, 2)
  f[:, :, 2] = -170.0
  cost, event = support.observe(f, vel, z)
  assert not cost.any() and not event["touchdown"].any()
  f[:, 0] = torch.tensor([110.0, 0, 0])
  z[:, 0] = -0.24
  for _ in range(3):
    cost, event = support.observe(f, vel, z)
    assert event["side"][:, 0].all() and not event["loaded"][:, 0].any()
    assert event["missed"][:, 0].all() and (cost > 0).all()
  support.reset(torch.tensor([1]))
  f[:, 0] = torch.tensor([0, 0, -170.0])
  vel[:, 0, 0] = 0.50
  _, event = support.observe(f, vel, z)
  assert event["touchdown"][:, 0].tolist() == [True, False]
  assert event["unstable_touchdown"][:, 0].tolist() == [True, False]
  assert not support.observe(f, vel, z)[1]["touchdown"].any()
