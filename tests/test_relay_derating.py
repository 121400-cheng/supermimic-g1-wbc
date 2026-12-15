"""Construct a knee demand that passes nominal screening and fails at 55 percent."""

import pytest
import torch

from relay_policy import bias_for, choose
from relay_torque import TorqueGuard, PITCH, LIMITS
from tools.relay_derating import rescore, summary


@pytest.mark.parametrize("protect", [False, True])
def test_derating_changes_issued_lift_but_not_nominal_buffer(protect):
    guard = TorqueGuard(dict(schema=1, indices=PITCH, limit_nm=LIMITS, kp=[100.]*6, kd=[1.]*6,
                             scale=[1.]*6, error_nm=[.5]*6, lag_s=.020, brake_s=.004, play_rad=.002))
    packet, base = torch.zeros(1, 999), torch.zeros(1, 29)
    base[0, 3] = .7
    # Previous target equals Base. The 120 mrad option is excluded by slew alone.
    packet[0, 904] = .7
    lift = torch.tensor([[[0., .09, .12], [0., 0., 0.]]])
    reach = torch.zeros_like(lift)
    cost = torch.tensor([[[3., 2., 1.], [0., 0., 0.]]])
    slew = lift <= .10
    torque = guard(packet, base, bias_for(lift, reach))
    d = dict(lifts=lift, reaches=reach, cost=cost, valid=torch.tensor([[True]]),
             step=torch.zeros(1, 2, 3), slew_ok=slew, torque_ok=torque, feasible=slew & torque,
             no_guard=choose(cost, slew, lift, protect), winner=choose(cost, slew & torque, lift, protect))
    result = rescore(guard, packet, base, d, protect)
    assert result["100"]["first_changed"] == 0
    assert result["55"]["first_changed"] == result["55"]["rejected"] == 1
    assert result["55"]["full_lift_retained"] == 0 and result["55"]["slew_feasible"] == 2
    assert summary(result["55"])["lift_retained_fraction"] == 0.
    assert all(row["zero_preserved"] == row["active_feet"] == 1 for row in result.values())
    assert guard.limit_nm.flatten().tolist() == list(LIMITS)
    d["torque_ok"] = ~torque
    with pytest.raises(ValueError, match="Nominal"):
        rescore(guard, packet, base, d, protect)
