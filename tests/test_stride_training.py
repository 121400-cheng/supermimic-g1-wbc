"""CPU checks for the observation-only selector and the training-only stride targets."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from foothold_training import GapSupport  # noqa: E402
from loco4d_policy import add_fallback, gap_route, load_perceptive_state  # noqa: E402
from stride_training import StrideTargets  # noqa: E402


def test_route_requires_lateral_agreement_and_deck():
    scans = torch.zeros(7,7,9)
    scans[1,:,5:] = .23
    scans[2,2:4,3] = -.6
    scans[3,2:5,3] = -.6
    scans[4] = -.6
    scans[5,1:6,2] = -.38
    scans[6,1:6,2] = -.39
    decisions = [[False],[False],[False],[True],[False],[False],[True]]
    for scan in (scans, scans.flip(1)):
        assert gap_route(scan.flatten(1)).tolist() == decisions


def test_missing_returns_must_be_masked_before_routing():
    from perception_training import CausalScan
    surface = torch.zeros(1,7,9)
    surface[:,2:5,4:7] = -.6
    scan = surface.flatten(1)
    # Legacy missing-as-deep input is indistinguishable from a real gap.
    assert gap_route(scan).item()
    filtered = CausalScan(1,"cpu").push(scan,scan != -.6)
    assert not gap_route(filtered).item()


def test_fallback_blocks_trainable_adapter_gradients():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import test_export_alignment as ex
    a = ex._small_actor()
    add_fallback(a,a.state_dict())
    wrapped = ex.PerceptiveDeployOnnx(a,ex.WIDTHS)
    x = torch.full((1,997),.08)
    wrapped(x).sum().backward()
    assert torch.count_nonzero(wrapped.delta_act_head.weight.grad) == 0
    assert all(p.grad is None for p in wrapped.fallback.parameters())
    x[:,-63:].view(1,7,9)[:,:,2] = -.60
    wrapped(x).sum().backward()
    assert torch.count_nonzero(wrapped.delta_act_head.weight.grad) > 0


def test_routing_and_export_match_independent_experts():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import test_export_alignment as ex
    a = ex._small_actor()
    b = copy.deepcopy(a)
    with torch.no_grad():
        b.delta_act_head.bias.add_(.5)
        b.delta_z_head.bias.add_(.75)
    active = ex.PerceptiveDeployOnnx(a,ex.WIDTHS)
    fallback = ex.PerceptiveDeployOnnx(b,ex.WIDTHS)
    add_fallback(a, b.state_dict())
    assert not any(p.requires_grad for p in a.fallback.parameters())
    fresh = ex._small_actor()
    load_perceptive_state(fresh, a.state_dict())
    wrapper = ex.PerceptiveDeployOnnx(fresh,ex.WIDTHS)
    session = ex._export(wrapper,"perceptive",ex.align_perceptive.SOURCE)
    x = torch.zeros(1,997)
    for n in range(6):
        x[:,-63:] = .12
        x[:,-63:].view(1,7,9)[:,1:n+1,4] = -.50
        expected = (active if n>=3 else fallback)(x)
        assert torch.equal(wrapper(x),expected)
        got, = session.run(["actions"],{"obs":x.numpy()})
        np.testing.assert_allclose(got,expected.detach().numpy(),atol=1.e-5)
    broken = dict(a.state_dict())
    del broken["fallback.delta_z_head.weight"]
    with pytest.raises(RuntimeError):
        load_perceptive_state(ex._small_actor(),broken)
    b.base.cmd_scale.add_(.01)
    with pytest.raises(ValueError, match="backbone"):
        add_fallback(ex._small_actor(),b.state_dict())


def example():
    g = GapSupport(torch.tensor([4,4,4,0]),"contact")
    s = StrideTargets(g)
    kwargs = dict(rows=torch.zeros(4,dtype=torch.long), before_x=torch.tensor([[1.08,1.03]]*4),
                  before_z=torch.tensor([[.11,.0]]*4), ankle_x=torch.tensor([[1.12,1.03]]*4),
                  sole_z=torch.tensor([[.05,.0]]*4), fell=torch.tensor([0,0,1,0],dtype=torch.bool),
                  noisy_scan=torch.zeros(4,63), hit=torch.tensor([0,1,0,0],dtype=torch.bool),
                  load=torch.tensor([[0.,50.]]*4))
    return g,s,kwargs


def test_interpolated_crossing_one_shot_landing_and_partial_reset():
    g,s,k = example()
    first = s.score(**k)
    assert first.tolist() == pytest.approx([14.,0,0,0])
    assert not s.score(**k).any()
    g.earned[:,:,0] = True
    k["hit"].zero_()
    # Row 2 stays terminal until reset. A real rollout resets it before the next step.
    assert s.score(**k).tolist() == [24.,0.,0.,0.]
    assert not s.score(**k).any()
    ids = torch.tensor([1])
    g.reset(ids)
    s.reset(ids)
    assert s.score(**k).tolist() == pytest.approx([0.,14.,0.,0.])
    row = s.flush()
    assert (row["high_swings"], row["close_support"], row["clean_landings"]) == (2,2,1)
    assert not any(s.flush().values())
    assert s.report()["policy_samples"] == 20


def test_support_and_late_collision_do_not_earn_clean_credit():
    g,s,k = example()
    k["load"][:,0] = 20.
    assert not s.score(**k).any()
    k["load"].zero_()
    assert s.score(**k)[0].item() == pytest.approx(8.)
    k["hit"][0] = True
    g.earned[:,:,0] = True
    assert not s.score(**k).any()
    assert s.flush()["clean_landings"] == 0


def test_episode_reset_ignores_stale_route():
    _,s,k = example()
    s.score(**k)
    s.reset(torch.tensor([1,3]))
    k["noisy_scan"].view(4,7,9)[:,:,3] = -.6
    s.score(**k)
    row = s.flush()
    assert (row["route_flips"], row["off_course_samples"], row["routed_samples"]) == (2,1,4)
