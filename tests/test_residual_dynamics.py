"""Synthetic residual alignment, sagittal symmetry, training and deployability checks."""

from io import BytesIO

import numpy as np
import pytest
import torch

from residual_dynamics import MAX_RAD, SCALE, TAU_S, WIDTH, ResidualDynamics
from tools import train_residual as train


def reflect_legs(x):
    return x[..., [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]] * x.new_tensor([1, -1, -1, 1, 1, -1]*2)


def test_leg_exchange_equivariance_and_no_scan_input():
    model = ResidualDynamics().eval()
    obs, command = torch.randn(8, 997), torch.randn(8, 29)
    mirror, target = obs.clone(), command.clone()
    mirror[:, :30] *= torch.tensor([1, -1, 1]*10)
    mirror[:, 30:60] *= torch.tensor([-1, 1, -1]*10)
    for i in (60, 350, 640):
        block = mirror[:, i:i+290].reshape(-1, 10, 29)
        block[:, :, :12] = reflect_legs(block[:, :, :12])
    target[:, :12] = reflect_legs(target[:, :12])
    x = model.features(obs, command)
    assert x.shape == (8, 2, WIDTH)
    torch.testing.assert_close(model.features(mirror, target), x.flip(1))
    torch.testing.assert_close(model(mirror, target), model(obs, command).flip(1))
    obs[:, 930:] = 200.
    command[:, 12:] = -300.
    torch.testing.assert_close(model.features(obs, command), x)


def test_scaled_target_and_previous_pd_units():
    model = ResidualDynamics()
    obs, command = torch.zeros(2, 997), torch.zeros(2, 29)
    obs[:, 321], obs[:, 611], obs[:, 901] = .1, 2., .5
    command[:, 0] = .35
    x = model.features(obs, command)
    extra = x[:, 0, -60:].reshape(2, 5, 12)
    assert extra[0, :, 0].tolist() == pytest.approx([.35, .35-.5*SCALE[0], .5*SCALE[0]-.1-TAU_S*2,
                                                     .040, .1-.040], abs=1.e-7)
    with torch.no_grad():
        model.net[-1].bias[1] = 100.
    out = model(obs, command)
    assert out.shape == (2, 2) and torch.all(out == MAX_RAD)


def test_features_do_not_see_future_labels_or_following_action():
    rng = np.random.default_rng(712)
    n = 8
    history = rng.normal(size=(n+10, 3, 29)).astype(np.float32)
    obs = np.zeros((n, 997), dtype=np.float32)
    action = history[10:, 2].copy()
    tick, valid = 10*np.arange(1, n+1), np.ones(n, dtype=bool)
    valid[1] = False
    scale = np.float32([*SCALE, *([1]*17)])
    control = dict(indices=[0, 4, 6, 10], tau_s=TAU_S, scale=scale[[0, 4, 6, 10]])
    model = ResidualDynamics()
    beta = np.zeros((7, 2))
    beta[0] = [.001, -.003]

    def rows():
        index = np.arange(n)[:, None]+np.arange(10)
        obs[:, 60:930] = history[index].transpose(0, 2, 1, 3).reshape(n, -1)
        return train.episode(model, obs, action, tick, valid, control, beta, scale)

    x, y = rows()
    assert x.shape == (2*(n-3), WIDTH)
    q = history[9:12, 0]
    axis = (q[:, 4]-q[:, 0])*.5
    np.testing.assert_allclose(y[0].numpy(), axis[1:]-axis[0]-beta[0], atol=1.e-6)
    history[11, 0, 4] += .05
    history[11, 2, 4] += .1
    action[1, 4] += .1
    other_x, other_y = rows()
    torch.testing.assert_close(other_x[:2], x[:2])
    assert (other_y[0, 1]-y[0, 1]).item() == pytest.approx(.025, abs=1.e-6)


def test_metrics_keep_tail_regressions_and_group_episodes():
    before = np.array([.02, -.01, .001])
    correction = np.array([.015, -.005, .06])
    stats = train.compare(before, correction, np.array([2, 2, 7]))
    assert stats["n"] == 3 and stats["episodes"] == 2 and stats["episodes_lower_rmse"] == 1
    assert stats["hybrid"]["max_mrad"] == pytest.approx(59.)
    assert stats["hybrid"]["p99_mrad"] > stats["arx"]["p99_mrad"]
    assert stats["near_limit"] == 1


def test_legacy_onnx_matches_dynamic_pytorch_inputs():
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = ResidualDynamics().eval()
    obs, target = torch.randn(1, 997), torch.randn(1, 29)
    buf = BytesIO()
    torch.onnx.export(model, (obs, target), buf, input_names=["obs", "target"], output_names=["residual"],
                      opset_version=17, dynamo=False)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    session = ort.InferenceSession(buf.getvalue(), settings, providers=["CPUExecutionProvider"])
    for x, u in ((obs, target), (-obs, target*.3)):
        (y,) = session.run(None, {"obs": x.numpy(), "target": u.numpy()})
        np.testing.assert_allclose(y, model(x, u).detach().numpy(), atol=1.e-6)
