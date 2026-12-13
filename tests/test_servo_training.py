"""Actuation hypotheses, numerical limits, episode isolation and the actual CUDA plant."""
from collections import Counter
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from servo_training import ServoBank, mapping, settings, step


def dummy_model():
    n = 29
    return SimpleNamespace(
        nu=n, nv=n+6, nq=n+7, actuator_trnid=np.arange(n, 0, -1)[:, None],
        actuator_ctrllimited=np.zeros(n), actuator_forcelimited=np.ones(n),
        actuator_gear=np.ones((n, 1)), actuator_dyntype=np.zeros(n), actuator_gaintype=np.zeros(n),
        actuator_biastype=np.ones(n), actuator_trntype=np.zeros(n),
        actuator_gainprm=np.full((n, 1), 100.), actuator_biasprm=np.tile([0., -100., -2.], (n, 1)),
        actuator_forcerange=np.arange(1, n+1)[:, None]*np.array([[-1., 1.]]))


def test_gain_order_and_inversion_guard():
    m = dummy_model()
    _, kp, kd, limit = mapping(m)
    assert (kp == 100).all() and (kd == 2).all() and list(limit) == list(range(29, 0, -1))
    m.actuator_ctrllimited[0] = 1.
    with pytest.raises(ValueError):
        mapping(m)
    m.actuator_ctrllimited[0] = 0.
    m.actuator_biasprm[2, 1] = -99.
    with pytest.raises(ValueError):
        mapping(m)


def test_coverage():
    from tools.check_servo_training import parameters
    rows = [settings(i) for i in range(64)]
    assert Counter(row[0] for row in rows) == {0:16, 1:8, 2:8, 3:8, 4:24}
    assert len(set(rows[40:])) == 8
    for i, (_, w, f, a) in enumerate(rows):
        play, friction, tau = parameters(i)
        assert (1000*w, f, a) == pytest.approx((play, friction, 1-np.exp(-2/tau) if tau else 1))
        assert play != 2. and friction != .0025 and tau != 4.
    with pytest.raises(ValueError):
        settings(64)


def test_reversal_and_current_velocity():
    z = torch.zeros(1, dtype=torch.double)
    ref = prev = z
    for target, expect in [(0., 0.), (.03, .028), (.027, .028), (.025, .027), (-.04, -.038)]:
        ctrl, load, ref, prev, delta = step(z+target, z, z, z+100, z+2, z+10,
                                            z+.002, z, z+1, ref, prev)
        assert ctrl.item() == pytest.approx(expect)
        assert not load.any() and not delta.any()
    # Hard clipping before lag. The second step reverses commanded torque via dq alone.
    ctrl, load, ref, prev, _ = step(z+2, z, z-1, z+10, z+2, z+4, z, z+.01, z+.25, z, z)
    assert prev.item() == 1 and load.item() > 0
    assert (10*ctrl+2).item() == pytest.approx(1)
    ctrl, load, _, prev, _ = step(z+2, z, z+13, z+10, z+2, z+4, z, z+.01, z+.25, ref, prev)
    assert prev.item() == -.25 and load.item() < 0
    assert (10*ctrl-26).item() == pytest.approx(-.25)


def bank(mode):
    data = SimpleNamespace(qpos=torch.zeros(16, 36), qvel=torch.ones(16, 35),
                           qfrc_applied=torch.ones(16, 35))
    return ServoBank(dummy_model(), data, torch.zeros(16, 29), mode, 9)


def test_nominal_never_changes_target_or_base_wrench():
    b = bank("nominal")
    target = torch.linspace(-1., 1., 29).repeat(16, 1)
    b.reset(slice(None), target)
    b.account()
    with pytest.raises(RuntimeError):
        b.report()
    for _ in range(10):
        assert torch.equal(b.apply(target), target)
    assert (b.data.qfrc_applied[:, :6] == 1).all()
    assert not b.data.qfrc_applied[:, 6:].any()
    assert b.report()["counts"] == [16, 0, 0, 0, 0]
    assert not any(b.report()["maxima"].values())


def test_isolated_draws_and_reset():
    state = torch.get_rng_state()
    a, b = bank("randomized"), bank("randomized")
    for x in (a,b):
        x.reset(slice(None), torch.zeros_like(x.reference))
        x.apply(torch.full_like(x.reference, 1.))
    assert torch.equal(state, torch.get_rng_state()) and torch.equal(a.code, b.code)
    assert (a.data.qfrc_applied[:, 6:] * a.data.qvel[:, 6:] <= 0).all()
    a.reset(slice(1, 5), torch.full_like(a.reference, .4))
    for field in ("code", "torque", "reference", "values"):
        assert torch.equal(getattr(a, field)[5:], getattr(b, field)[5:])
    assert not a.torque[1:5].any() and not a.data.qfrc_applied[1:5, 6:].any()
    assert (a.reference[1:5] == .4).all()


@pytest.mark.skipif(not os.environ.get("PERCEPTIVE_SMOKE_CHECKPOINT"), reason="requires mjlab, CUDA and g++")
def test_actual_warp_forces_against_cpp():
    from tools.check_servo_training import check
    result = check()
    assert result["joint_ticks"] == 65*60*29
    assert result["saturated"] > 0 and result["partial_resets"] == 17
