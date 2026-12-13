"""Independent time and reset checks for the 2 ms training path."""
import os

import torch
import pytest

from deployment_timing import (DRAW_COUNT, TICKS, delay_ticks, targets_by_tick,
                               heading_trace, sample_state, gravity)


def test_durations_have_equal_nominal_mean_but_different_allocations():
    draws = torch.arange(DRAW_COUNT)
    s, a = delay_ticks(draws, "tick")
    assert set(zip(s.tolist(), a.tolist())) == {(i,j) for i in range(7) for j in range(7)}
    old_s, old_a = delay_ticks(draws, "step")
    assert not old_s.any() and set(old_a.tolist()) == {0,10}
    assert int((s+a).sum()) == int(old_a.sum()) == DRAW_COUNT*5
    with pytest.raises(ValueError):
        delay_ticks(draws, "unknown")


def test_command_switches_inside_period_without_feedback_blend():
    old = torch.arange(11.)[:,None].repeat(1,29)
    new = old - 50
    applied = targets_by_tick(old,new,torch.arange(11))
    for tick in range(TICKS):
        for delay in range(11):
            assert torch.equal(applied[tick,delay],new[delay] if tick >= delay else old[delay])


def state():
    q = torch.zeros(11,4,36)
    v = torch.zeros(11,4,35)
    q[:,:,3] = 1
    q[:,:,7:] = torch.arange(11)[:,None,None]+10.
    v[:,:,6:] = torch.arange(11)[:,None,None] * 2
    v[:,:,5] = 1
    return q, v


def test_delayed_feedback_all_terms_and_imu():
    q,v = state()
    delays = torch.tensor([0,1,4,6])
    sample,wz,yaw = sample_state(q,v,delays,torch.zeros(4),torch.full((4,29),10.))
    assert sample.shape == (4,64)
    assert torch.equal(sample[:,6],10-delays)
    assert torch.equal(sample[:,-1],2*(10-delays))
    torch.testing.assert_close(yaw,torch.full((4,),.02))
    torch.testing.assert_close(wz,-1.6*.002*(10-delays))
    # Altering newer states must not change earlier policy inputs or heading.
    q[7:,:,7:] = 90.
    v[7:,:,5:] = 42.
    other,head,_ = sample_state(q,v,delays,torch.zeros(4),torch.full((4,29),10.))
    assert torch.equal(sample[2:],other[2:]) and torch.equal(wz[2:],head[2:])


def test_heading_reset_and_no_double_count_at_boundary():
    q,v = state()
    g = gravity(q[:,:,3:7])
    first = heading_trace(g,v[:,:,3:6],torch.zeros(4))
    second = heading_trace(g,v[:,:,3:6],first[-1])
    torch.testing.assert_close(second[-1],torch.full((4,),.04))
    g[5:7,1] = torch.tensor([-1.,0.,0.])
    third = heading_trace(g,v[:,:,3:6],first[-1])
    assert (third[5:8,1]==0.).all()
    assert third[-1,1].item() == pytest.approx(.006)
    assert torch.equal(second[:,0],third[:,0])


def test_projected_gravity_and_finite_heading_clip():
    q,v = state()
    q[:,:,3:7] = torch.tensor([.5,.5,.5,.5])
    s,wz,_ = sample_state(q,v,torch.zeros(4,dtype=torch.long),torch.full((4,),2.),torch.zeros(4,29))
    torch.testing.assert_close(s[0,:3],torch.tensor([0.,-1.,0.]))
    assert (wz == -.85).all()


@pytest.mark.skipif(not os.environ.get("PERCEPTIVE_SMOKE_CHECKPOINT"),
                    reason="requires mjlab and CUDA")
def test_cuda_substep_capture_and_partial_reset(monkeypatch):
    from perceptive_wbc import create_perceptive_terrain_env

    env = create_perceptive_terrain_env("", 8, "cuda:0", seed=173, foot_contacts=True,
                                        straight=True, strict_solver=True, transport="tick")
    try:
        env.reset()
        link = env.action_manager.get_term("joint_pos")
        robot = env.scene["robot"]
        write = robot.set_joint_position_target
        received = []

        def record(target, *args, **kwargs):
            received.append(target.clone())
            return write(target, *args, **kwargs)

        monkeypatch.setattr(robot, "set_joint_position_target", record)
        link.arrival.fill_(4)
        link.sensor.fill_(3)
        obs, *_ = env.step(torch.full_like(link.previous, .3))
        state = obs["actor"].clone()
        link.feedback(state)
        torch.testing.assert_close(state[:, 6:35], link.q[7,:,7:] - robot.data.default_joint_pos
                                   + robot.data.encoder_bias)
        torch.testing.assert_close(state[:, 35:64], link.v[7,:,6:])
        torch.testing.assert_close(link.q[10,:,7:], robot.data.joint_pos)
        prior = link.previous.clone()
        assert len(received) == 10 and not torch.equal(prior, link.offset)
        for t, value in enumerate(received):
            torch.testing.assert_close(value, (link.offset if t < 4 else prior) - robot.data.encoder_bias)
        ids = torch.tensor([1,3,7], device=prior.device)
        link.yaw.fill_(.25)
        env.reset(env_ids=ids)
        prior[ids] = link.offset[ids]
        torch.testing.assert_close(link.previous, prior)
        assert not link.yaw[ids].any() and (link.yaw == .25).sum() == 5
        received.clear()
        link.arrival.fill_(6)
        env.step(torch.full_like(link.previous, -.2))
        assert len(received) == 10
        for t, value in enumerate(received):
            expected = prior if t < 6 else link.previous
            torch.testing.assert_close(value, expected - robot.data.encoder_bias)
    finally:
        env.close()
