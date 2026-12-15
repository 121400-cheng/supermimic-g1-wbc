"""Calibration split integrity, causal scan quality, equal-trajectory estimates and ONNX parity."""

import numpy as np
import pytest
import torch

from step_policy import bounds
from tools import calibrate_uncertainty as fit
from uncertainty_policy import FEATURES, UncertaintyModel, geometry_discount, risk_features


def sample(column=3, n=1):
    packet = torch.zeros(n, 999)
    packet[:, 934:997].reshape(-1, 7, 9)[:, :, column] = -.60
    _, near, far = bounds(packet[:, 934:997])
    packet[:, 997:] = torch.cat((near, far), dim=1)
    contact = torch.zeros(n, 2, 10)
    contact[:, :, 4] = 1.
    contact[:, :, 9] = .15
    return packet, contact, contact.clone()


def test_geometry_separates_vote_deficit_shift_and_truncation():
    x, _, _ = sample()
    assert geometry_discount(x).item() == 1.
    assert geometry_discount(sample(0)[0]).item() == .5
    y = x.clone()
    y[:, -2:] += .175
    assert geometry_discount(y).item() == pytest.approx(.5)
    grid = x[:, 934:997].reshape(7, 9)
    grid[1:3, 3] = 0.
    assert geometry_discount(x).item() == pytest.approx(.6)
    grid[3, 3] = 0.
    assert geometry_discount(x).item() == 0.
    grid[1:4, 3] = -.6
    grid[1:3, 4] = -.25
    assert geometry_discount(x).item() == pytest.approx(.6)
    grid[3, 4] = -.25
    assert geometry_discount(x).item() == 0.


@pytest.mark.parametrize("edges", [(-9., -9.), (.3, .1), (.8, 1.)])
def test_missing_crossed_or_impossible_edges_disable_geometry(edges):
    x, _, _ = sample()
    x[:, -2:] = torch.tensor(edges)
    assert geometry_discount(x).item() == 0.


def test_risk_is_seed_symmetric_and_per_foot():
    x, a, b = sample(n=3)
    model = UncertaintyModel()
    r = model(x, a, b)
    b[0, 0, 9] += .02
    b[1, 0, 4], b[1, 0, 5] = 0., 1.
    x[2, 901:907] = .5
    out = model(x, a, b)
    assert out.shape == (3, 2) and torch.isfinite(out).all() and (out >= 0).all()
    assert torch.equal(out, model(x, b, a))
    assert (out[:, 0] > r[:, 0]).all() and torch.equal(out[:, 1], r[:, 1])
    assert risk_features(x, a, b).shape == (3, 2, len(FEATURES))


def test_routes_partition_only_the_old_holdout():
    rows = []
    for courses in fit.ROUTES.values():
        for name in courses:
            rows.extend(dict(actor=str(i), case=name, course=name, split="holdout")
                        for i in range(16 if name.startswith("gap") else 2))
    unused = dict(actor="s1", case="old", course="old", split="regression")
    split = fit.split_rows([unused, *rows])
    assert [len(group) for group in split.values()] == [34, 18, 18]
    for invalid in (rows[:-1], [*rows, rows[0]], [*rows, dict(rows[0], split="regression")],
                    [*rows, dict(unused, split="holdout")]):
        with pytest.raises(ValueError):
            fit.split_rows(invalid)


def test_calibration_weights_each_trajectory_once_and_never_shrinks_radius():
    ids = torch.tensor([0] * 20 + [1])
    y = torch.tensor([.01] * 20 + [.05])
    assert fit.quantile(y, ids).item() == pytest.approx(.05)
    data = dict(ids=ids, y=y, x=torch.zeros(len(y), len(FEATURES)))
    model = UncertaintyModel()
    assert fit.calibrate(model, data) == pytest.approx(.05)
    assert model.offset.item() == pytest.approx(.045)
    fit.calibrate(model, {**data, "y": y * 0})
    assert model.offset.item() == 0


def test_opset17_stays_data_dependent(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = UncertaintyModel()

        def forward(self, packet, a, b):
            return self.model(packet, a, b), geometry_discount(packet)

    model = Wrapper().eval()
    path = tmp_path / "radius.onnx"
    names = ["packet", "primary", "peer"]
    torch.onnx.export(model, sample(), path, opset_version=17, dynamo=False, input_names=names)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for column in (0, 2, 4, 8):
        x, a, b = sample(column)
        b[0, 1, 9] -= .025
        x[:, -2:] -= .02
        out = session.run(None, dict(zip(names, (x.numpy(), a.numpy(), b.numpy()), strict=True)))
        for expected, actual in zip(model(x, a, b), out, strict=True):
            np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-6)
