"""Automated pytest regression suite for `wbc_core.py` & ONNX deployment contracts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wbc_core import (
  SmoothTwinCritic,
  charbonnier_penalty,
  clamp_norm_obs,
  safe_yaw_quat,
  sanitize_and_clip_grads_,
  scale_grad,
)


def test_safe_yaw_quat_gimbal_lock_no_explosion() -> None:
  """90-deg Y-pitch face-plant must produce finite bounded gradients (< 2.0)."""
  q = torch.tensor(
    [[math.sqrt(0.5), 1e-7, math.sqrt(0.5), 0.0]], dtype=torch.float32, requires_grad=True
  )
  qy = safe_yaw_quat(q, eps=0.05)
  assert torch.isfinite(qy).all()
  loss = qy.sum()
  loss.backward()
  grad_norm = float(q.grad.norm().item())
  assert math.isfinite(grad_norm) and grad_norm < 2.0, f"Expected <2.0, got {grad_norm}"


def test_charbonnier_bounded_slope() -> None:
  """Charbonnier penalty gradient must saturate at +/-1.0 for huge errors."""
  x = torch.tensor([-100.0, 0.0, 100.0], requires_grad=True)
  y = charbonnier_penalty(x, delta=0.1).sum()
  y.backward()
  assert torch.allclose(x.grad, torch.tensor([-1.0, 0.0, 1.0]), atol=1e-3)


def test_scale_grad_identity_forward_scaled_backward() -> None:
  x = torch.tensor([2.0, -3.0], requires_grad=True)
  y = scale_grad(x, 0.5)
  assert torch.allclose(y, x)
  y.sum().backward()
  assert torch.allclose(x.grad, torch.tensor([0.5, 0.5]))


def test_clamp_norm_obs_and_sanitize_grads() -> None:
  x = torch.tensor([float("nan"), float("inf"), -25.0, 3.0, 25.0])
  y = clamp_norm_obs(x, limit=10.0)
  assert torch.isfinite(y).all()
  assert float(y.min()) == -10.0 and float(y.max()) == 10.0

  p = torch.nn.Parameter(torch.zeros(4))
  p.grad = torch.tensor([float("nan"), 100.0, -100.0, 0.5])
  raw_n, post_n = sanitize_and_clip_grads_([p], max_norm=1.0, clip_value=0.5)
  assert torch.isfinite(p.grad).all()
  assert float(p.grad.abs().max()) <= 0.5 + 1e-6
  assert float(post_n) <= 1.0 + 1e-5 and float(raw_n) > 1.0


def test_smooth_twin_critic_forward_and_min() -> None:
  c = SmoothTwinCritic(32, hidden_dims=(64, 64))
  x = torch.randn(8, 32)
  v1, v2 = c.both(x)
  vmin = c(x)
  assert vmin.shape == (8, 1)
  assert torch.allclose(vmin, torch.minimum(v1, v2))


@pytest.mark.parametrize(
  ("rel_path", "expected_dim"),
  [
    ("results/onnx/policy_unified_flagship_g1.onnx", 934),
    ("results/onnx/policy_perceptive_g1.onnx", 997),
  ],
)
def test_exported_onnx_io_contract(rel_path: str, expected_dim: int) -> None:
  """Verify exported ONNX models load in ONNXRuntime and output finite 29-DoF actions."""
  ort = pytest.importorskip("onnxruntime")
  repo_root = Path(__file__).resolve().parent.parent
  p = repo_root / rel_path
  if not p.exists():
    pytest.skip(f"{rel_path} not present")
  sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
  inp = sess.get_inputs()[0]
  assert inp.name == "obs" and int(inp.shape[1]) == expected_dim
  obs = np.zeros((1, expected_dim), dtype=np.float32)
  obs[0, 2] = -1.0
  obs[0, 933] = 0.73
  act = sess.run(["actions"], {"obs": obs})[0]
  assert act.shape == (1, 29) and np.isfinite(act).all()
