"""Portable tests for the offline G1 physics comparison."""

import numpy as np
import pytest

from tools.physics_parity import (
    actuator_order,
    check,
    error,
    first_riser_mask,
    metrics,
    targets,
    verify_trial,
)


def test_maps_transmission_ids_not_actuator_index():
    ids = [2, 3, 1]
    np.testing.assert_array_equal(np.array([20, 30, 10])[actuator_order(ids, 3)], [10, 20, 30])
    for invalid in ([0, 2, 3], [1, 1, 3], [1, 2]):
        with pytest.raises(ValueError):
            actuator_order(invalid, 3)


def test_unclipped_target_and_bias_sign():
    p = dict(default_joint_pos=np.array([0.25, -0.5]), action_scale=np.array([0.5, 0.25]))
    command = targets(p, np.array([3.0, -2.0]))
    np.testing.assert_allclose(command, [1.75, -1.0])
    bias = np.array([0.009, -0.004])
    q = np.array([0.4, -0.3])
    np.testing.assert_allclose(command - bias - q, command - (q + bias))


def test_excludes_base_and_compares_identical_physics_ticks():
    q = np.zeros((4, 11, 36))
    v = np.zeros((4, 11, 35))
    tau = np.zeros((4, 10, 29))
    ref = q.copy(), v.copy(), None, tau.copy()
    q[:, :, 0] = -7.5
    q[0, 10, 7] = 0.3
    v[2, 1, 6] = -0.5
    tau[1, 0, 15] = 1.0
    result = metrics(q, v, tau, ref)
    assert result["air"]["t2_ms"]["dq_rad_s"]["max"] == 0.5
    assert result["contact"]["t2_ms"]["dq_rad_s"]["max"] == 0
    assert result["contact"]["t20_ms"]["q_rad"]["max"] == 0.3
    assert result["air"]["t20_ms"]["q_rad"]["max"] == 0
    assert result["contact"]["first_torque_nm"]["max"] == 1.0


def test_bad_or_missing_data_fails_closed():
    for a, b in (([], []), ([np.nan], [1]), ([[1]], [1]), ([1, 2], [1])):
        with pytest.raises(ValueError):
            error(a, b)
    with pytest.raises(RuntimeError):
        check("angle", error([1], [0]), 1e-5)


def test_first_riser_exclusion_depends_on_geometry_only():
    poses = np.zeros((3, 36))
    poses[:, 3] = 1
    poses[1:, 0] = 0.10
    poses[2, 3:7] = (0.0, 0.0, 0.0, 1.0)  # facing backwards
    mask = first_riser_mask(poses)
    assert mask[0].all() and mask[2].all()
    assert (~mask[1]).sum() == 7
    assert (~mask[1].reshape(7, 9)[:, -1]).all()


def test_solver_and_velocity_bounds_are_enforced():
    q = np.zeros((4, 11, 36))
    v = np.zeros((4, 11, 35))
    tau = np.zeros((4, 10, 29))
    report = dict(
        actor_corruption=False,
        actuator_delay_ticks=[[0, 0]],
        physics=dict(training="euler", deployment="euler"),
        steps=metrics(q, v, tau, (q, v, None, tau)),
    )
    verify_trial("step", report)
    report["steps"]["contact"]["t20_ms"]["dq_rad_s"]["max"] = 0.1
    with pytest.raises(RuntimeError, match="velocity"):
        verify_trial("step", report)
    report["physics"]["training"] = "implicitfast"
    with pytest.raises(RuntimeError, match="solver"):
        verify_trial("tick", report)
