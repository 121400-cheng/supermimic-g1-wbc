"""CPU-only update-boundary PPO checkpoint tests with no simulator dependency."""
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ppo_checkpoint import load_checkpoint, save_checkpoint


@pytest.fixture(autouse=True)
def isolated_randomness():
  state = random.getstate(), np.random.get_state(), torch.get_rng_state()
  random.seed(42)
  np.random.seed(17)
  torch.random.default_generator.manual_seed(41)
  yield
  random.setstate(state[0])
  np.random.set_state(state[1])
  torch.set_rng_state(state[2])


def trainer():
  actor = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.2), torch.nn.Linear(3, 3))
  critic = torch.nn.Linear(3, 1)
  return dict(actor=actor, critic=critic,
              actor_opt=torch.optim.AdamW([{"params": actor[0].parameters(), "lr": .02},
                                          {"params": actor[2].parameters(), "lr": .005}]),
              critic_opt=torch.optim.AdamW(critic.parameters(), lr=.01),
              config={"scan": {"rays": 63, "robust": True}, "gains": [1, 2.5]})


def update(t):
  x = torch.randn(8, 3) + random.gauss(0, 1) + np.random.normal()
  losses = []
  for name in ("actor", "critic"):
    opt = t[name + "_opt"]
    opt.zero_grad(set_to_none=True)
    loss = t[name](x).square().mean()
    loss.backward()
    opt.step()
    losses.append(loss.item())
  return losses


def test_next_update_matches_after_restart(tmp_path):
  path = tmp_path / "nested" / "ppo.pt"
  before = trainer()
  update(before)
  before["actor"][0].eval()
  before["actor_opt"].param_groups[1]["lr"] = .00075
  before["critic_opt"].param_groups[0]["lr"] = .0003
  save_checkpoint(path, update=5, **before)
  expected_rng = random.random(), np.random.rand(), torch.rand(1).item()
  expected = update(before)
  resumed = trainer()
  assert load_checkpoint(path, **resumed) == 5
  assert not resumed["actor"][0].training and resumed["actor"][1].training
  assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected_rng
  assert update(resumed) == expected
  for name in ("actor", "critic"):
    for key in (name, name + "_opt"):
      torch.testing.assert_close(before[key].state_dict(), resumed[key].state_dict(), rtol=0, atol=0)
  save_checkpoint(path, update=6, **resumed)
  assert torch.load(path, map_location="cpu", weights_only=True)["update"] == 6


@pytest.mark.parametrize("problem", ["config", "version", "update", "order", "shape", "cuda"])
def test_incompatible_snapshot_does_not_modify_trainer(tmp_path, problem):
  path = tmp_path / "ppo.pt"
  save_checkpoint(path, update=1, **trainer())
  other = trainer()
  snapshot = torch.load(path, map_location="cpu", weights_only=True)
  if problem == "config":
    other["config"]["scan"]["robust"] = 1  # JSON true and 1 must differ.
  elif problem == "version":
    snapshot["version"] = 999
  elif problem == "update":
    snapshot["update"] = -1
  elif problem == "order":
    other["actor_opt"].param_groups.reverse()
  elif problem == "shape":
    snapshot["critic"]["bias"] = torch.zeros(8)
  else:
    snapshot["rng"]["torch_cuda"].append(torch.zeros(3, dtype=torch.uint8))
  torch.save(snapshot, path)
  weights = other["actor"][0].weight.detach().clone()
  cpu = torch.get_rng_state()
  with pytest.raises(ValueError):
    load_checkpoint(path, **other)
  assert torch.equal(weights, other["actor"][0].weight) and torch.equal(cpu, torch.get_rng_state())


def test_interrupted_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
  path = tmp_path / "ppo.pt"
  train = trainer()
  save_checkpoint(path, update=1, **train)
  previous = path.read_bytes()

  def interrupted(data, dst):
    dst.write(b"incomplete")
    raise OSError("simulated full disk")
  monkeypatch.setattr(torch, "save", interrupted)
  with pytest.raises(OSError):
    save_checkpoint(path, update=2, **train)
  assert path.read_bytes() == previous
  assert list(tmp_path.iterdir()) == [path]
