"""No training logs or simulator needed."""
from io import BytesIO

import numpy as np
import pytest
import torch

from relay_torque import LIMITS, PITCH, TorqueGuard
from tools.fit_relay_torque import samples


def config():
    return dict(schema=1, indices=list(PITCH), limit_nm=list(LIMITS), scale=[.5]*6,
                kp=[100.]*6, kd=[2.]*6, error_nm=[5.]*6, lag_s=.020, brake_s=.004, play_rad=.002)


def inputs():
    packet = torch.zeros(2, 999)
    base = torch.zeros(2, 29)
    bias = torch.zeros(2, 2, 49, 3)
    base[0, 0] = 2.  # 100 Nm on left hip, already above the physical cap.
    bias[0, 0, 1:3, 0] = torch.tensor([.01, -.01])
    base[0, 10] = -.88  # Right ankle is near its reduced budget.
    bias[0, 1, 3:5, 2] = torch.tensor([-.01, .01])
    packet[1, 321+3] = -1.15
    packet[1, 611+3] = -4.
    # Knee demand goes from 123 to 131 Nm. The reduced budget is 132.2 Nm.
    bias[1, 0, 5:7, 1] = torch.tensor([.02, .01])
    return packet, base, bias


def test_zero_relief_and_separate_lag_endpoints():
    p, a, b = inputs()
    mask = TorqueGuard(config())(p, a, b)
    assert mask.shape == (2, 2, 49) and mask.dtype == torch.bool
    assert mask[..., 0].all()
    assert (~mask).nonzero().tolist() == [[0, 0, 1], [0, 1, 3], [1, 0, 5]]
    # Other observations and non-pitch joints cannot affect this guard.
    p[:, :321] = 123.
    p[:, 640:] = -42.
    a[:, 15:] = 10.
    assert torch.equal(mask, TorqueGuard(config())(p, a, b))


def test_report_rejects_invalid_parameters():
    for change in (dict(error_nm=[float("nan")]*6), dict(limit_nm=[100.]*6),
                   dict(indices=list(reversed(PITCH))), dict(kp=[0.]*6), dict(lag_s=.0)):
        with pytest.raises(ValueError):
            TorqueGuard(config() | change)


def test_proxy_respects_action_clock_and_history():
    obs = np.zeros((3, 997))
    action = np.zeros((3, 29))
    action[0, 3] = .2
    obs[1:, 901:930] = action[:-1]
    obs[0, 611+3] = 1.
    obs[1, 321+3] = .02
    obs[1, 611+3] = 1.
    tick = np.array([10, 20, 30])
    x = samples(obs, action, tick, config())
    np.testing.assert_allclose(x[0, :, 1], [8., 6., 6., .6])
    action[1, 3] = 1.
    with pytest.raises(ValueError, match="alignment"):
        samples(obs, action, tick, config())


def test_onnx_guard_matches_torch():
    ort = pytest.importorskip("onnxruntime")
    guard = TorqueGuard(config()).eval()
    args = inputs()
    stream = BytesIO()
    torch.onnx.export(guard, args, stream, opset_version=17, dynamo=False,
                      input_names=["packet", "base", "bias"], output_names=["mask"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(stream.getvalue(), opts, providers=["CPUExecutionProvider"])
    feed = {x.name: t.numpy() for x, t in zip(session.get_inputs(), args, strict=True)}
    np.testing.assert_array_equal(session.run(None, feed)[0], guard(*args).numpy())
