"""ContactSwitch training isolation, constrained fit and inference contract."""
from io import BytesIO

import numpy as np
import pytest
import torch

from relay_contact import ContactSwitch, STATES
from tools.fit_relay_contact import fit, folds, membership


def model():
    return ContactSwitch(dict(states=list(STATES), gains=[1., .85, .6, .1]))


def test_free_onset_and_memory_are_distinct_and_mirrored():
    p = torch.zeros((1, 2, 10))
    p[0, 0, 2] = p[0, 1, 8] = 1.
    m = model()
    z = m(None, None, p)
    assert z.dtype == torch.float32 and z.shape == (1, 2, 8)
    torch.testing.assert_close(z[0, 0], torch.tensor([1., 1., .6]+[.1]*5))
    torch.testing.assert_close(z[0, 1], torch.tensor([1.]*4+[.85]*4))
    p[..., 9] = -9.
    assert torch.equal(z.flip(1), m(None, None, p.flip(1)))
    with pytest.raises(ValueError):
        ContactSwitch(dict(states=list(STATES), gains=[1., .85, .1, .6]))


def test_ordered_lad_pools_violations_and_ignores_zero_commands():
    x = np.array([[1., -2., 1., 1., 0.]])
    y = np.array([[.2, -1.6, .4, -.9, 99.]])
    w = np.eye(4)[[0, 1, 2, 3, 3]][None]
    np.testing.assert_allclose(fit(x, y, w), [.8, .8, .4, 0.])
    with pytest.raises(ValueError):
        fit(x*0., y, w)
    with pytest.raises(ValueError):
        membership(np.zeros((1, 9)))


def test_all_correlated_episodes_stay_in_the_same_fold():
    rows = [dict(actor=f"{arm}_s{seed}", case=f"gap{c}_offset5_v75_{p}") for c in range(5)
            for seed in (1, 2) for p in ("clean", "combined") for arm in ("mpc", "horizon")]
    uses = np.zeros(len(rows))
    for course, train, test in folds(rows):
        assert train.sum() == 32 and test.sum() == 8
        assert all(row["case"].startswith(course+"_v") == held for row, held in zip(rows, test))
        uses += test
    assert np.all(uses == 1)
    rows[-1] = rows[-2]
    with pytest.raises(ValueError):
        list(folds(rows))


def test_opset_17_matches_numpy_estimator_with_dynamic_batch():
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    m = model().eval()
    p = torch.rand((4, 2, 10), generator=torch.Generator().manual_seed(15))
    p[..., :9] /= p[..., :9].sum(-1, keepdim=True)
    buf = BytesIO()
    torch.onnx.export(m, (torch.zeros(1, 999), torch.zeros(1, 2, 4), p[:1]), buf, dynamo=False,
                      input_names=["packet", "phase", "contact"], output_names=["gain"], opset_version=17,
                      dynamic_axes={"contact": {0: "batch"}, "gain": {0: "batch"}})
    sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"contact": p.numpy()})[0]
    expected = membership(p[..., :9].numpy().reshape(-1, 9))@m.gains.numpy()
    np.testing.assert_allclose(out, expected.reshape(4, 2, 8), atol=1.e-6)
