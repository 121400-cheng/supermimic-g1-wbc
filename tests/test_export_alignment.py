"""4D training, export, and archive checks that run without mjlab or a GPU."""

from __future__ import annotations

import hashlib

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from loco4d_policy import Loco4DDeployOnnx, PerceptiveDeployOnnx, perceptive_mean_action
from tools import align_perceptive, export_aligned
from wbc_core import clamp_norm_obs


WIDTHS = [3, 3, 29, 29, 29]


class _HistoryNorm(nn.Module):
  def forward(self, x):
    return clamp_norm_obs((x - 0.2) / 0.5)


def _small_actor():
  """Exercise the real deployment adapters with small deterministic layers."""
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(12)
    base = nn.Module()
    base.obs_dim = 93
    base.history_length = 10
    base.obs_normalizer = _HistoryNorm()
    base.register_buffer("cmd_offset", torch.tensor([0.0, 0.0, 0.0, 0.72]))
    base.register_buffer("cmd_scale", torch.tensor([2.0, 1.32, 3.35, 0.25]))
    base.loco4d_encoder = nn.Linear(934, 8)
    nn.init.constant_(base.loco4d_encoder.bias, 3.0)  # make omission of Tanh visible
    base.decoder = nn.Linear(938, 29)
    actor = nn.Module()
    actor.base = base
    actor.scan_dim = 63
    actor.scan_trunk = nn.Linear(63 + 4 + 93, 16)
    actor.delta_z_head = nn.Linear(16, 8)
    actor.delta_act_head = nn.Linear(16, 29)
  return actor.eval()


def _export(wrapper, name, source):
  sample_hash = hashlib.sha256(b"test checkpoint").hexdigest()
  data = export_aligned._export(wrapper.eval(), name, source, sample_hash)
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
  meta = session.get_modelmeta().custom_metadata_map
  assert meta["run_path"] == f"supermimic_{name}_aligned"
  assert meta["source_metadata_sha256"] == align_perceptive.SHA256[source]
  assert meta["source_checkpoint_sha256"] == sample_hash
  assert len(meta["joint_names"].split(",")) == 29
  return session


@torch.no_grad()
def test_training_and_onnx_match_for_flat_partial_and_full_gate():
  actor = _small_actor()
  base = actor.base
  blind = _export(Loco4DDeployOnnx(base, WIDTHS), "blind", align_perceptive.REFERENCE)
  perceptive = _export(PerceptiveDeployOnnx(actor, WIDTHS), "perceptive", align_perceptive.SOURCE)
  hist = torch.linspace(-0.8, 0.9, 930).reshape(1, 10, 93)
  hist[0, 2, :5] = torch.tensor([float("nan"), float("inf"), -float("inf"), 100.0, -100.0])
  cmd = torch.tensor([[0.58, -0.20, 0.4, 0.73]])
  # Pack by term, with time varying inside each term as in the CPU controller.
  terms = [t.flatten(1) for t in hist.split(WIDTHS, dim=-1)]
  obs = torch.cat([*terms, cmd], dim=-1)
  normalized = base.obs_normalizer(hist)
  flat = normalized.flatten(1)
  cmd_n = (cmd - base.cmd_offset) / base.cmd_scale
  latent = torch.tanh(base.loco4d_encoder(torch.cat([cmd_n, flat], dim=-1)))
  expected_blind = base.decoder(torch.cat([latent, flat], dim=-1))
  blind_out, = blind.run(["actions"], {"obs": obs.numpy()})
  np.testing.assert_allclose(blind_out, expected_blind.numpy(), rtol=1e-5, atol=1e-5)

  for height, gate in [(0.0, 0.0), (0.05, 0.5), (-0.15, 1.0)]:
    scan = torch.zeros(1, 63)
    scan[0, 42] = height
    features = actor.scan_trunk(torch.cat([scan, cmd, normalized[:, -1]], -1))
    z = latent + gate * actor.delta_z_head(features)
    expected = base.decoder(torch.cat([z, flat], -1)) + 2.5 * gate * actor.delta_act_head(features).tanh()
    training = perceptive_mean_action(base, actor, hist, cmd, scan)
    torch.testing.assert_close(training, expected)
    deployed, = perceptive.run(["actions"], {"obs": torch.cat([obs, scan], -1).numpy()})
    np.testing.assert_allclose(deployed, expected.numpy(), rtol=1e-5, atol=1e-5)
    if gate == 0.0:
      np.testing.assert_allclose(deployed, blind_out, rtol=1e-5, atol=1e-5)


def test_candidate_is_validated_and_never_overwrites(tmp_path):
  output = tmp_path / "candidate.onnx"
  report = align_perceptive.align(output)
  assert not report["checkpoint_reexport"]
  assert all(c["candidate_max_abs"] < 1e-5 for c in report["zero_scan_checks"])
  metadata = {p.key: p.value for p in onnx.load(output).metadata_props}
  assert metadata["candidate_source_sha256"] == align_perceptive.SHA256[align_perceptive.SOURCE]
  with pytest.raises(FileExistsError):
    align_perceptive.align(output)
  assert hashlib.sha256(output.read_bytes()).hexdigest() == report["candidate_sha256"]


def test_unknown_source_is_rejected_before_writing(tmp_path, monkeypatch):
  monkeypatch.setattr(align_perceptive, "ARCHIVE", tmp_path)
  (tmp_path / align_perceptive.SOURCE).write_bytes(b"unrecognized")
  output = tmp_path / "candidate.onnx"
  with pytest.raises(ValueError, match="SHA256"):
    align_perceptive.align(output)
  assert not output.exists()


def test_checkpoint_export_refuses_existing_directory(tmp_path):
  with pytest.raises(FileExistsError):
    export_aligned.export_aligned(tmp_path / "missing", tmp_path)
  assert list(tmp_path.iterdir()) == []


def test_full_precision_metadata_checks_order_and_round_trip():
  archive = onnx.load_model_from_string(align_perceptive._read_archive(align_perceptive.REFERENCE))
  metadata = {p.key: p.value for p in archive.metadata_props}
  names = metadata["joint_names"].split(",")
  values = {k: np.array(metadata[k].split(","), dtype=np.float64) for k in export_aligned.CONTROL_FIELDS}
  values["action_scale"][0] += 0.00031234
  updates, errors = export_aligned._validated_controls(metadata, names, values)
  assert errors["action_scale"]["max_abs_delta"] == pytest.approx(0.00031234)
  for key in export_aligned.CONTROL_FIELDS:
    np.testing.assert_array_equal(np.array(updates[key].split(","), dtype=np.float64), values[key])
  with pytest.raises(ValueError, match="order"):
    export_aligned._validated_controls(metadata, names[::-1], values)
  values["joint_stiffness"][7] += 0.001
  with pytest.raises(ValueError, match=names[7]):
    export_aligned._validated_controls(metadata, names, values)
