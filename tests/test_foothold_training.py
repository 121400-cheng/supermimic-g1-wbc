"""Verify the offline objective, its contact timing, and isolation from non-gap courses."""
import pytest
import torch

import ascent_training as ascent
import foothold_training as fh


@pytest.mark.parametrize("row,width", [(0,.18), (1,.26)])
def test_decks_and_floor(row,width):
    for c in range(4):
        assert fh.course_boxes(c,row) == ascent.course_boxes(c,row)
    boxes = fh.course_boxes(4,row)
    assert boxes[1][1]-boxes[1][0] == pytest.approx(1.40)
    assert boxes[3] == pytest.approx((1.10, 1.10+width, -1.))
    assert boxes[4] == pytest.approx((2.50+width,2.54+2*width,-1.))
    for i in range(2):
        assert boxes[3+i][:2] == (boxes[i][1], boxes[i+1][0])
    assert sum(fh.WEIGHTS) == pytest.approx(1.)


@pytest.mark.parametrize("row", (0,1))
def test_continuous_floor_and_sil_edges(row):
    a,b,c,floor = fh.isolated_boxes(4,row)
    w = fh.WIDTHS[row]
    assert floor == (-1.5,7.5,-1.)
    assert a[0] == -1.0 and 1.1 < a[1] <= 1.100003
    assert b[0]-a[1] == pytest.approx(w,abs=3e-6)
    assert b[1]-b[0] == pytest.approx(1.40)
    assert c[0]-b[1] == pytest.approx(w+.04)
    assert c[1] == pytest.approx(6.54+2*w)
    for i in range(4):
        assert fh.isolated_boxes(i,row) == ascent.course_boxes(i,row)


def test_commands_are_course_conditioned_and_valid():
    c = torch.arange(5).repeat(100)
    out = fh.commands(c)
    assert (out[:,3] == .73).all() and not out[:,1:3].any()
    for i, (a,b) in enumerate([(.44,.76)]*4+[fh.GAP_VX]):
        speed = out[c==i,0]
        assert (speed >= a).all() and (speed <= b).all()


def test_consecutive_agrees_with_streaming_even_mid_period():
    rng = torch.Generator().manual_seed(481)
    mask = torch.rand((100,10,2,2),generator=rng) > .13
    previous = torch.randint(0,20,(100,2,2),generator=rng)
    longest, tail = fh.consecutive(mask,previous)
    expect = torch.zeros_like(previous)
    for m in mask.unbind(1):
        previous = m*(previous+1)
        expect = torch.maximum(expect,previous)
    assert torch.equal(longest,expect) and torch.equal(tail,previous)


def patches(n=1):
    return torch.zeros((n,10,2,3,6))


def obs(bank, x, *, fell=False, ankle=.5, z=.0):
    n = len(bank.gap)
    return bank.observe(x, torch.zeros(n,3), torch.zeros(n,dtype=torch.long),
                        torch.full((n,2),ankle),torch.full((n,2),z),
                        torch.full((n,),fell),torch.full((n,63),-.60))


def test_normals_force_and_centroids():
    x = patches()
    x[:,:,:,0] = torch.tensor([50.,0.,-1.,11.0,1.,1.])
    x[:,:,:,1] = torch.tensor([150.,0.,-1.,11.4,1.,1.])
    x[0,4,0,2] = torch.tensor([500.,1.,0.,11.1,.9,1.])
    x[0,5,0,2] = torch.tensor([500.,0.,-1.,11.1,0.,1.])
    wall, fz, center = fh.loads(x,torch.tensor([[10.,2.,1.]]))
    assert wall.sum() == 1 and wall[0,4,0]
    assert (fz == 200).all()
    torch.testing.assert_close(center,torch.full_like(center,1.3))
    x[...,5] = 0.
    assert not any(t.any() for t in fh.loads(x,torch.zeros(1,3)))


def test_short_wall_seen_only_on_substeps_and_control_not_rewarded():
    x = patches(2)
    x[:,3:5,0,0] = torch.tensor([31.,-1.,0.,1.1,-.02,1.])
    for mode in ("contact","control"):
        bank = fh.GapSupport(torch.tensor([4,3]),mode)
        r = obs(bank,x)
        counts = bank.flush()
        assert r[1] == 0 and r[0].item() == pytest.approx(-2.6 if mode=="contact" else 0)
        assert counts["wall_intervals"] == counts["hidden_wall_intervals"] == counts["gap_samples"] == 1
        assert counts["gap_ticks"] == 10 and counts["wall_ticks"] == 2
        assert bank.report()["policy_samples"] == 2
        assert not any(bank.flush().values())


def test_dwell_reset_staged_and_not_repeatable():
    bank = fh.GapSupport(torch.tensor([4,4,1]),"contact")
    x = patches(3)
    x[:,:,:,0] = torch.tensor([40.,0.,-1.,1.35,0.,1.])
    assert not obs(bank,x).any()
    bank.reset(torch.tensor([1]))
    assert obs(bank,x).tolist() == [36.,0.,0.]
    assert obs(bank,x).tolist() == [0.,36.,0.]
    assert not obs(bank,x).any()
    x[:,:,:,0,3] = 3.1
    assert not obs(bank,x).any()
    assert obs(bank,x).tolist() == [36.,36.,0.]
    info = bank.flush()
    assert info["first_support"] == info["second_support"] == 2
    assert info["applied_reward"] == 144.


@pytest.mark.parametrize("condition",["edge","low_load","interruption","fall"])
def test_faults_cannot_earn_landing(condition):
    bank = fh.GapSupport(torch.tensor([4]),"contact")
    x = patches()
    x[:,:,:,0] = torch.tensor([40.,0.,-1.,1.35,0.,1.])
    if condition == "edge":
        x[:,:,:,0,3] = 1.281
    if condition == "low_load":
        x[:,:,:,0,0] = 19.99
    if condition == "interruption":
        x[:,5] = 0.
    for _ in range(3):
        assert obs(bank,x,fell=condition=="fall").item()==0.
    assert not bank.earned.any()


def test_low_foot_cost_and_sensor_overflow():
    x = patches()
    bank = fh.GapSupport(torch.tensor([4]),"contact")
    assert obs(bank,x,ankle=1.2,z=-.02).item() < 0
    assert obs(bank,x,ankle=1.2,z=.07).item()==0
    x[0,0,0,0,5] = fh.SLOTS+1
    obs(bank,x)
    with pytest.raises(RuntimeError):
        bank.flush()
