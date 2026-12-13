"""Hand-counted corner cases for offline adoption and actuator timing."""
import pytest

from tools.replay_waits import PROFILES, compare, timeline


def test_fifo_and_adoption():
    times = timeline(30, PROFILES["delay"], [9,1,4])
    # Policy results 1 and 2 become available only 4 ms apart.
    assert times["policy_seq"].tolist() == [0]*9 + [1]*2 + [2]*13 + [3]*6
    assert times["applied_seq"].tolist() == [0]*13 + [1]*2 + [2]*13 + [3]*2
    assert times["applied_age_us"][[12,13,15,28]].tolist() == [0,26000,18000,24000]
    assert times["scan_age_us"][[0,10,19,20]].tolist() == [0,20000,38000,20000]
    assert times["action_age_us"][[0,8,9,11,24]].tolist() == [0,0,18000,10000,16000]
    assert times["send_age_us"][:6].tolist() == [0,2000,4000,6000,8000,8000]


def test_partial_tail_and_sync():
    times = timeline(11, PROFILES["clean"], [0,0])
    assert times["policy_seq"].tolist() == [1]*10 + [2]
    assert times["applied_age_us"][-2:].tolist() == [18000,0]
    assert timeline(11, PROFILES["clean"], [1,2])["policy_seq"][-1] == 1


@pytest.mark.parametrize("waits",([1], [-1,3], [1,10], [1,.5]))
def test_requires_one_complete_schedule(waits):
    with pytest.raises(ValueError):
        timeline(11, PROFILES["clean"], waits)


def test_pair_by_case_and_order():
    rows = [dict(case=i,order=order,passed=bool(p),fall=False)
            for i, results in enumerate(((1,1,1),(1,0,1),(0,1,1)))
            for order,p in zip(("ab","sync","ba"),results)]
    scores = compare(rows[::-1])
    assert scores["stable_pass"] == 1
    assert scores["lost_any"] == [2] and scores["gained_both"] == [1]
    for broken in [rows[1:],rows + [rows[0]]]:
        with pytest.raises(ValueError):
            compare(broken)
