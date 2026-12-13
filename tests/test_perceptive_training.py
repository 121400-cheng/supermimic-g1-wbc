"""Opt-in CUDA smoke test for the actual mjlab training loop.

Set PERCEPTIVE_SMOKE_CHECKPOINT to the unified_flagship_g1 directory. Only the
episode limit and first-step fall flags are injected. Outputs go to tmp_path.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(
  not os.environ.get("PERCEPTIVE_SMOKE_CHECKPOINT"),
  reason="requires mjlab, CUDA and PERCEPTIVE_SMOKE_CHECKPOINT",
)
def test_partial_resets_and_timeout_bootstrap(monkeypatch, tmp_path):
  import perceptive_wbc as train

  factory = train.create_perceptive_terrain_env
  reward = train.compute_perceptive_reward_and_done
  critic_forward = train.SmoothTwinCritic.forward
  gae = train.compute_gae
  history = train.advance_history
  resets = []
  steps = []
  terminal_inputs = []
  terminal_predictions = []
  env = None

  def make_env(*args, **kwargs):
    nonlocal env
    env = factory(*args, **kwargs)
    assert not env.cfg.auto_reset and not env.cfg.commands
    env.cfg.episode_length_s = 2 * env.step_dt
    reset = env.reset

    def checked_reset(*, env_ids=None):
      obs, extras = reset(env_ids=env_ids)
      ids = slice(None) if env_ids is None else env_ids
      data = env.scene["robot"].data
      relative_z = data.root_link_pos_w[ids, 2] - env.scene.env_origins[ids, 2]
      torch.testing.assert_close(relative_z, torch.full_like(relative_z, 0.765))
      torch.testing.assert_close(data.joint_pos[ids], data.default_joint_pos[ids])
      assert not obs["actor"][ids, -29:].any()
      assert not env.episode_length_buf[ids].any()
      if env_ids is None:
        env.episode_length_buf[:2] = 1  # first two time out on the first step
      else:
        resets.append(env_ids.tolist())
      return obs, extras

    monkeypatch.setattr(env, "reset", checked_reset)
    return env

  def checked_reward(robot, scan, cmd, issued, *args):
    torch.testing.assert_close(scan, train.distances_to_height_scan(env.scene["height_scan"].data.distances))
    assert (env.episode_length_buf > 0).all()  # reward is measured before reset
    rew, fell = reward(robot, scan, cmd, issued, *args)
    if not steps:
      fell[1:3] = True  # simultaneous fall/timeout and a fall alone
    timeout = (env.episode_length_buf >= env.max_episode_length) & ~fell
    obs = env.get_observations()["actor"]
    terminal_inputs.append(torch.cat([
      obs[:, :64], issued, robot.data.root_link_lin_vel_w, cmd, scan,
    ], dim=1)[timeout])
    steps.append(rew.clone())
    return rew, fell

  def checked_critic(critic, inputs):
    value = critic_forward(critic, inputs)
    # In this staggered scenario every terminal critic batch has 1 or 3 rows.
    if len(inputs) < env.num_envs:
      torch.testing.assert_close(inputs[:, :-2], terminal_inputs[-1])
      terminal_predictions.append(value.flatten().clone())
    return value

  def checked_history(*args):
    hist, p1, p2 = history(*args)
    ids = args[-1]
    assert not p1[ids].any() and not p2[ids].any()
    torch.testing.assert_close(hist[ids], hist[ids, -1:].expand(-1, 10, -1))
    return hist, p1, p2

  def checked_gae(rewards, values, last, term, trunc, timeout):
    assert term[0].tolist() == [False, True, True, False]
    assert trunc[0].tolist() == [True, True, False, False]
    assert torch.isfinite(timeout).all() and not timeout[term].any()
    torch.testing.assert_close(rewards, torch.stack(steps))
    adv, ret = gae(rewards, values, last, term, trunc, timeout)
    torch.testing.assert_close(ret[term], rewards[term])
    mask = trunc & ~term
    assert mask.sum() == 6 and timeout[mask].abs().sum() > 0
    torch.testing.assert_close(timeout[mask], torch.cat(terminal_predictions))
    torch.testing.assert_close(ret[mask], rewards[mask] + 0.99 * timeout[mask])
    return adv, ret

  monkeypatch.setattr(train, "create_perceptive_terrain_env", make_env)
  monkeypatch.setattr(train, "compute_perceptive_reward_and_done", checked_reward)
  monkeypatch.setattr(train.SmoothTwinCritic, "forward", checked_critic)
  monkeypatch.setattr(train, "advance_history", checked_history)
  monkeypatch.setattr(train, "compute_gae", checked_gae)
  train.run_train(SimpleNamespace(
    warmstart_ckpt=Path(os.environ["PERCEPTIVE_SMOKE_CHECKPOINT"]),
    output_dir=tmp_path, motions="", num_envs=4, rollout_steps=4, iters=1,
    ppo_epochs=1, scan_lr=4e-4, legacy_scan_groups=False,
  ))
  assert resets == [[0, 1, 2], [3], [0, 1, 2], [3]]
  for name in ("actor_perceptive.pt", "critic_perceptive.pt"):
    state = torch.load(tmp_path / name, map_location="cpu", weights_only=True)
    assert all(torch.isfinite(t).all() for t in state.values())
