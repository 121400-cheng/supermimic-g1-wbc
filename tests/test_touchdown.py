"""First-load boundary conventions, masked supervision and portable inference."""
import numpy as np
import pytest
import torch

from step_policy import PHASE_INPUT, PhaseModel
from touchdown_policy import TouchdownModel
from tools.train_touchdown import classes, labels, objective, sha, train


def telemetry(n=90):
    fields = ("t", "stop", "survived", "fail_drop", "z_stance", "pelvis_tilt_deg",
              "torso_tilt_deg", "left_ankle_x", "right_ankle_x", "left_support_fz", "right_support_fz", "x")
    d = np.zeros(n, dtype=[(k, "f8") for k in fields])
    d["t"] = (np.arange(n) + 1) * .002
    d["x"] = 1 + d["t"]
    d["survived"] = 1
    return d


@pytest.mark.parametrize("delay,bin_id", [(1, 0), (10, 0), (11, 1), (70, 6), (71, 7), (80, 7)])
def test_exact_first_load_and_current_reference(delay, bin_id):
    d = telemetry()
    d["left_support_fz"][9] = 20  # Already loaded at the observation.
    d["right_support_fz"][9] = 19.999
    d["right_support_fz"][9 + delay:] = 20
    d["right_ankle_x"][9 + delay] = 1.32
    idx, side, dt, x, stats = labels(d, np.array([10, 20]))
    assert idx.tolist() == [0] and side.tolist() == [1] and dt.tolist() == [delay]
    assert x[0] == pytest.approx(.30)
    assert classes(torch.from_numpy(dt)).item() == bin_id
    assert stats["truncated"] == 1 and stats["loaded_feet"] == 1


@pytest.mark.parametrize("field,value,at", [("stop", 1, 9), ("survived", 0, 89), ("fail_drop", 1, 10),
                                           ("torso_tilt_deg", 26, 60), ("z_stance", -.36, 87)])
def test_must_be_healthy_even_after_load(field, value, at):
    d = telemetry()
    d["left_support_fz"][10] = 30
    d[field][at] = value
    idx, _, _, _, stats = labels(d, np.array([10]))
    assert not len(idx) and stats["unhealthy"] == 1 and stats["no_load"] == 0


def test_censored_windows_are_distinct_from_no_contact():
    d = telemetry(91)
    d["left_support_fz"][90] = 100
    _, side, delta, x, counts = labels(d, np.array([10, 20]))
    assert side.tolist() == [0, 1] and classes(torch.from_numpy(delta)).tolist() == [8, 8]
    assert counts["truncated"] == 1 and counts["no_load"] == 2 and np.isnan(x).all()
    model = TouchdownModel()
    loss = objective(model, torch.randn(2, PHASE_INPUT), torch.from_numpy(delta), torch.from_numpy(x))
    loss.backward()
    assert torch.isfinite(loss) and model.net[-1].bias.grad[9] == 0
    d["t"][10] = d["t"][9]
    with pytest.raises(ValueError, match="clock"):
        labels(d, np.array([10]))


def test_holdout_does_not_affect_training(tmp_path):
    source = tmp_path / "phase.pt"
    torch.save(dict(model=PhaseModel().state_dict()), source)
    x = torch.randn(27, PHASE_INPUT)
    delta, target, scene = torch.arange(1, 28), torch.randn(27), torch.arange(27) % 3
    data = dict(regression=(x, delta, target, scene))
    states = []
    for i in range(2):
        data["holdout"] = (x + i * 100, delta, target + i, scene)
        path = tmp_path / str(i) / "touchdown.pt"
        train(path, 42, source, sha(source), data, epochs=1)
        states.append(torch.load(path, weights_only=True)["model"])
    assert all(torch.equal(v, states[1][k]) for k, v in states[0].items())


def test_legacy_onnx_export_and_mirror(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = TouchdownModel().eval()
    obs = torch.zeros(2, 997)
    obs[0, 60 + 9 * 29 + 1] = .3
    obs[1, 60 + 9 * 29 + 7] = -.3
    expected = model(obs).detach().numpy()
    assert expected.shape == (2, 2, 10) and expected.dtype == np.float32
    np.testing.assert_allclose(expected[:, :, :9].sum(-1), 1., atol=1e-6)
    np.testing.assert_allclose(expected[0], expected[1, ::-1], atol=1e-6)
    path = tmp_path / "touchdown.onnx"
    torch.onnx.export(model, obs[:1], path, input_names=["obs"], output_names=["prediction"],
                      opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for i in range(2):
        actual, = session.run(None, {"obs": obs[i:i + 1].numpy()})
        np.testing.assert_allclose(actual[0], expected[i], atol=1e-6)
