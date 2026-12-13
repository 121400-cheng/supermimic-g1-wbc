"""Tests for geometry and reward-only state, no simulator or GPU required."""
import pytest
import torch

from ascent_training import AscentSupport, RISES, TREADS, course_boxes, straight_commands


@pytest.mark.parametrize("row", [0, 1])
def test_five_straight_risers_and_two_gaps(row):
    for col in [1, 2, 3]:
        boxes = course_boxes(col, row)
        assert len(boxes) == 7 and boxes[0][1:] == (1., 0.)
        for i, (left, right, height) in enumerate(boxes[1:-1], 1):
            assert left == boxes[i-1][1]
            assert right-left == pytest.approx(TREADS[row])
            assert height == pytest.approx(i*RISES[col])
        assert boxes[-1][2] == boxes[-2][2]
        assert boxes[-1][0] == boxes[-2][1]
        assert boxes[-1][1] > 5.4+1.1  # look ahead at end of course
    flat, gap = course_boxes(0, row), course_boxes(4, row)
    assert len(flat) == 1 and len(gap) == 3
    assert (gap[2][0]-gap[1][1])-(gap[1][0]-gap[0][1]) == pytest.approx(.04)


def observe(state, x=(1.04, 1.05), z=(.08, .08), load=(True, True), *, lateral=0., fell=False):
    n = len(state.best)
    return state.observe(torch.tensor([x]*n), torch.tensor([z]*n), torch.tensor([load]*n),
                         torch.zeros(n, dtype=torch.long), torch.full((n,), lateral), torch.full((n,), fell))


def test_exposure_and_partial_reset():
    state = AscentSupport(torch.tensor([0, 3, 4, 3]), "cpu")
    assert not observe(state)[0].any()
    r, counts = observe(state)
    assert r.tolist() == [0., 23., 0., 23.]
    assert counts.tolist() == [4, 2, 0, 0]
    state.reset(torch.tensor([1]))
    assert not observe(state)[0].any()
    assert observe(state)[0].tolist() == [0., 23., 0., 0.]


@pytest.mark.parametrize("interrupt", [dict(x=(1.001, 1.001)), dict(load=(False, False)),
                                        dict(z=(.01, .01)), dict(lateral=.91), dict(fell=True),
                                        dict(x=(1.42, 1.46), z=(.16, .16))])
def test_short_load_and_riser_switch_do_not_count(interrupt):
    state = AscentSupport(torch.tensor([3]), "cpu")
    observe(state)
    assert not observe(state, **interrupt)[1][:3].any()
    assert not observe(state)[1][:3].any()
    assert observe(state)[1][:3].tolist() == [2, 1, 0]


def test_alternating_support_and_repeated_contact_do_not_farm_reward():
    state = AscentSupport(torch.tensor([3]), "cpu")
    for foot, bonus in [((True,False), 7.), ((False,True), 16.)]:
        observe(state, load=foot)
        assert observe(state, load=foot)[0].item() == bonus
    observe(state, x=(.8, .7))
    observe(state)
    assert not observe(state)[0].any()
    upper = dict(x=(2.54, 2.57), z=(.4, .4))
    observe(state, **upper)
    r, counts = observe(state, **upper)
    assert counts.tolist() == [2,0,1,0] and r.item() == 33.
    assert not observe(state, **upper)[0].any()


def test_clearance_applies_only_to_swing_on_risers():
    state = AscentSupport(torch.tensor([3, 0, 4]), "cpu")
    low = dict(x=(.94,.94), z=(0.,0.), load=(False,True))
    reward, counts = observe(state, **low)
    assert reward[0] < 0 and not reward[1:].any() and counts[-1] == 1
    low["z"] = (.13, 0.)
    assert not observe(state, **low)[0].any()
    cmd = straight_commands(200, "cpu")
    assert torch.all((cmd[:, 0] >= .44) & (cmd[:, 0] <= .76))
    assert not cmd[:, 1:3].any() and torch.all(cmd[:, 3] == .73)
