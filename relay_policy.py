"""Relay ablations. Frozen Horizon predictors, causal load transition and pitch demand screening."""
from __future__ import annotations

import torch
from torch import nn

from horizon_policy import PITCH, attenuation
from lead_policy import adjusted_reach, controls
from relay_contact import ContactSwitch
from relay_torque import TorqueGuard
from step_policy import leg_delta
from uncertainty_policy import geometry_discount

# Load transition, protected request, predicted actuator demand.
FACTORS = {"horizon": (0, 0, 0), "switch": (1, 0, 0), "protect": (0, 1, 0),
           "guard": (0, 0, 1), "relay": (1, 1, 1)}


def committed(packet, phase, contact, peer):
    """Preserve reach on a committed crossing or when both predictors select the same bank."""
    near, far = packet[:, 997:998], packet[:, 998:999]
    mid = .5*(near+far)
    return (phase[..., 0] >= near) | ((contact[..., 9] >= mid) == (peer[..., 9] >= mid))


def bias_for(lift, reach):
    return torch.stack((-.5*lift-reach, lift, -.5*lift+reach), dim=-1)


def vertical_cost(mpc, packet, phase, contact, lift, reach, gain):
    """Only the vertical part of Horizon's objective changes. Horizontal travel is unaltered."""
    a, b = lift[..., None, None], reach[..., None, None]
    dx = a*mpc.lift_x+b*mpc.reach_x
    dz = a*mpc.lift_z+b*mpc.reach_z
    p = contact[:, :, None, :8]
    eta = ((p*(mpc.time-.009)).sum(-1, keepdim=True)+.16*(1.-p.sum(-1, keepdim=True))).clamp(.02, .16)
    now = phase[:, :, 0:1, None]
    x = now+(mpc.time/eta).clamp(0., 1.)*(contact[:, :, 9:10, None]-now)+dx
    blend = (mpc.time/.10).clamp(0., 1.)
    z = ((1.-blend)*phase[:, :, 1:2, None]+blend*phase[:, :, 3:4, None])*((.16-mpc.time)/.06).clamp(0., 1.)
    near, far = packet[:, None, None, 997:998], packet[:, None, None, 998:999]
    over = ((x-near+.08)/.08).clamp(0., 1.)*((far+.08-x)/.08).clamp(0., 1.)
    air = .35*mpc.ramp*(1.-p.cumsum(-1)).clamp(0., 1.)*over
    changed = dz*gain[:, :, None, :]

    def penalty(offset):
        return (p*.35*(offset/.035).square()+air*((.060-(z+offset))/.04).clamp_min(0.).square()).sum(-1)

    return penalty(changed)-penalty(dz)


def choose(cost, feasible, lift, protect):
    """Keep the largest feasible first lift. Resolve near-ties by fixed basis order, never blend."""
    eligible = feasible
    if protect:
        highest = torch.where(feasible, lift, torch.zeros_like(lift)).amax(-1, keepdim=True)
        eligible = feasible & (lift >= highest)
    masked = torch.where(eligible, cost, torch.full_like(cost, 1.e7))
    if protect:
        best = masked.amin(-1, keepdim=True)
        tied = eligible & (cost <= best+1.e-5*(1.+best.abs()))
        return tied.float().argmax(-1, keepdim=True)
    return masked.argmin(-1, keepdim=True)


class RelayHead(nn.Module):
    def __init__(self, frozen, switch, guard, arm):
        super().__init__()
        self.transition, self.protect, self.constrain = FACTORS[arm]
        self.source = frozen
        self.switch = ContactSwitch(switch)
        self.guard = TorqueGuard(guard)

    def diagnose(self, packet, base):
        prev = self.source
        lead, mpc = prev.lead, prev.mpc
        obs = packet[:, :997]
        phase, contact, peer = lead.phase(obs), lead.touchdown(obs), prev.peer(obs)
        weight = attenuation(prev.risk(packet, contact, peer), geometry_discount(packet))
        valid, height, intent, goal = controls(packet, phase, contact, True)
        agreed = committed(packet, phase, contact, peer)
        lift = height if self.protect else height*weight
        request = torch.where(agreed, intent, intent*weight) if self.protect else intent*weight
        target = base*lead.scale+leg_delta(lift, request)
        _, advance, lag = lead.servo_state(packet, target)
        assisted = adjusted_reach(request, advance, lag-prev.dynamics(obs, target))
        reach = request+weight*(assisted-request) if self.protect else assisted
        step = ((base-obs[:, 901:930])*lead.scale)[:, PITCH].reshape(-1, 2, 3)
        plan = mpc.assess(packet, phase, contact, goal, lift, reach, step)
        cost = plan["cost"]
        gain = self.switch(packet, phase, contact)
        if self.transition:
            cost = cost+vertical_cost(mpc, packet, phase, contact, lift, reach, gain)
        lifts = lift.unsqueeze(-1)*mpc.lift_basis[:, 0]
        reaches = reach.unsqueeze(-1)*mpc.reach_basis[:, 0]
        torque_ok = self.guard(packet, base, bias_for(lifts, reaches))
        slew_ok = plan["feasible"]
        feasible = slew_ok & torque_ok if self.constrain else slew_ok
        winner = choose(cost, feasible, lifts, self.protect)
        first_lift = lifts.gather(2, winner).squeeze(2)
        first_reach = reaches.gather(2, winner).squeeze(2)
        delta = leg_delta(first_lift, first_reach)
        action = torch.where(valid, base+delta/lead.scale, base)
        return dict(action=action, delta=delta, valid=valid, first_lift=first_lift, first_reach=first_reach,
                    weight=weight, agreed=agreed, height=height, intent=intent, goal=goal, request=request,
                    lift=lift, reach=reach, gain=gain, cost=cost, feasible=feasible, slew_ok=slew_ok,
                    torque_ok=torque_ok, winner=winner, step=step, lifts=lifts, reaches=reaches,
                    no_guard=choose(cost, slew_ok, lifts, self.protect))

    def forward(self, packet, base):
        return self.diagnose(packet, base)["action"]
