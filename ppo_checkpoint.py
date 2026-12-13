"""PPO update-boundary checkpoints, independent of mjlab.

Resume after constructing and resetting the environment and rollout buffers,
immediately before the next update. The simulator, episode history and custom
random generators are outside the checkpoint. A fresh rollout can differ.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

VERSION = 1


def _config(config):
  # Canonical JSON also distinguishes true, 1, and 1.0 in compatibility checks.
  encoded = json.dumps(config, sort_keys=True, allow_nan=False)
  if not isinstance(config, dict) or json.loads(encoded) != config:
    raise ValueError("Checkpoint configuration must be a JSON object with string keys")
  return encoded


def _check_update(update):
  if type(update) is not int or update < 0:
    raise ValueError("Expected a nonnegative count of completed PPO updates")


def _layout(module, optimizer):
  # Optimizer state is restored by position. A shape check alone cannot detect
  # swapped parameters of equal shape or a changed trainable adapter subset.
  names = {id(p): name for name, p in module.named_parameters()}
  try:
    groups = [[names[id(p)] for p in g["params"]] for g in optimizer.param_groups]
  except KeyError as exc:
    raise ValueError("Optimizer references an unrelated parameter") from exc
  return {"optimizer": type(optimizer).__module__ + "." + type(optimizer).__qualname__,
          "parameter_groups": groups, "trainable": [k for k, p in module.named_parameters() if p.requires_grad]}


def _rng():
  kind, keys, pos, cached, gauss = np.random.get_state()
  # NumPy arrays would need extra pickle globals. Retain only primitive values.
  return {"python": random.getstate(), "numpy": (kind, keys.tolist(), pos, cached, gauss),
          "torch_cpu": torch.get_rng_state(),
          "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def _validate_rng(state):
  random.Random(0).setstate(state["python"])
  kind, keys, pos, cached, gauss = state["numpy"]
  if kind != "MT19937" or len(keys) != 624 or not 0 <= pos <= 624 or cached not in (0, 1):
    raise ValueError("Invalid NumPy generator state")
  numpy_state = (kind, np.asarray(keys, dtype=np.uint32), pos, cached, gauss)
  np.random.RandomState(0).set_state(numpy_state)
  torch.Generator(device="cpu").set_state(state["torch_cpu"])
  # CPU-only trials should never trigger CUDA initialisation.
  count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
  if len(state["torch_cuda"]) != count:
    raise ValueError("Incompatible CUDA RNG device count")
  for i, rng in enumerate(state["torch_cuda"]):
    torch.Generator(device=f"cuda:{i}").set_state(rng)
  return numpy_state


def save_checkpoint(path, *, actor, critic, actor_opt, critic_opt, update: int, config: dict) -> None:
  """Atomically replace a trainer snapshot after a completed optimizer update.

  Config should contain only compatibility-critical JSON values. Both optimizer
  state dicts include the current learning rate of every parameter group.
  """
  _check_update(update)
  payload = {"format": "g1.ppo", "version": VERSION, "update": update,
             "config": json.loads(_config(config)), "rng": _rng()}
  for key, net, opt in (("actor", actor, actor_opt), ("critic", critic, critic_opt)):
    payload[key] = net.state_dict()
    payload[key + "_opt"] = opt.state_dict()
    payload[key + "_layout"] = _layout(net, opt)
    payload[key + "_training"] = {name: layer.training for name, layer in net.named_modules()}
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
  try:
    with tmp:
      torch.save(payload, tmp)
      tmp.flush()
      os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
  finally:
    Path(tmp.name).unlink(missing_ok=True)


def load_checkpoint(path, *, actor, critic, actor_opt, critic_opt, config: dict) -> int:
  """Restore a compatible trainer, returning the number of completed updates."""
  payload = torch.load(Path(path), map_location="cpu", weights_only=True)
  if (not isinstance(payload, dict) or payload.get("format") != "g1.ppo"
      or type(payload.get("version")) is not int or payload["version"] != VERSION):
    raise ValueError("Unsupported PPO checkpoint version or format")
  _check_update(payload["update"])
  if _config(payload["config"]) != _config(config):
    raise ValueError("Incompatible PPO checkpoint configuration")
  networks = (("actor", actor, actor_opt), ("critic", critic, critic_opt))
  for key, net, opt in networks:
    if payload[key + "_layout"] != _layout(net, opt):
      raise ValueError(f"Incompatible {key} optimizer or parameter order")
    saved, current = payload[key], net.state_dict()
    if (saved.keys() != current.keys() or any(saved[k].shape != v.shape or saved[k].dtype != v.dtype
                                              for k, v in current.items())
        or payload[key + "_training"].keys() != dict(net.named_modules()).keys()):
      raise ValueError(f"Incompatible {key} network")
    groups = payload[key + "_opt"]["param_groups"]
    if [len(g["params"]) for g in groups] != [len(g["params"]) for g in opt.param_groups]:
      raise ValueError(f"Incompatible {key} optimizer groups")
  state = payload["rng"]
  numpy_state = _validate_rng(state)
  for key, net, opt in networks:
    net.load_state_dict(payload[key], strict=True)
    opt.load_state_dict(payload[key + "_opt"])
    opt.zero_grad(set_to_none=True)
    for name, layer in net.named_modules():
      layer.training = payload[key + "_training"][name]
  random.setstate(state["python"])
  np.random.set_state(numpy_state)
  torch.set_rng_state(state["torch_cpu"])
  if state["torch_cuda"]:
    torch.cuda.set_rng_state_all(state["torch_cuda"])
  return payload["update"]
