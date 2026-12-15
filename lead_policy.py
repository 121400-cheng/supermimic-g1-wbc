"""Bounded G1 landing controller. Identical 999-float causal input to Fusion."""
from __future__ import annotations

import torch
from torch import nn

from step_policy import bounds, leg_delta

ARMS = ("plan", "servo", "lead")
LIFT, REACH = .125, .065
MAX_PREEMPHASIS = .020
REACH_LIMIT = .070


def unit(v):
    return v.clamp(0., 1.)


def channel(v):
    """Relative pitch targets, angles or velocities per foot. Invariant to equal hip/ankle lift bias."""
    return .5*(v[:, [4, 10]]-v[:, [0, 6]])


def adjusted_reach(request, advance, lag):
    """Apply the smaller of predicted tracking deficit and first-order command lead."""
    # Permit assistance only along an active request. Never create or reverse one.
    sign = request.sign()
    directed = torch.minimum(advance*sign, lag*sign)
    extra = torch.minimum(directed.clamp(0., MAX_PREEMPHASIS), .5*request.abs())
    return sign*(request.abs()+extra).clamp(max=REACH_LIMIT)


def controls(obs, phase, contact, predictive):
    """Hold the lift law fixed. Choose a bank using either the old +100 ms or the first-load estimate."""
    scan = obs[:, 934:997]
    visible, raw_near, raw_far = bounds(scan)
    cmd = obs[:, 930:934]
    x, _, xf, zf, p, pf = phase.unbind(-1)
    near, far = obs[:, 997:998], obs[:, 998:999]
    valid = (visible & (near < far) & ((near-raw_near).abs() <= .35) & ((far-raw_far).abs() <= .35)
             & (cmd[:, 0:1] > .34) & (cmd[:, 0:1] < 1.18) & (cmd[:, 1:2].abs() < .25)
             & (cmd[:, 3:4] > .64))
    free = valid.float()*unit((.40-p)/.30)
    moving = unit((xf-x-.025)/.085)
    on_course = free*moving*unit((far+.08-x)/.13)
    active = on_course*unit((xf-near+.12)/.15)
    lift = LIFT*active*unit((far+.10-xf)/.12)*unit((.10-zf)/.085)*(1.-.65*pf)
    if predictive:
        # Taper near impact and suppress the no-load bin. No timing or force label enters the actor.
        weights = obs.new_tensor([0., .05, .25, .55, .85, 1., 1., .95])
        opportunity = (contact[:, :, :8]*weights).sum(-1)
        landing_x = contact[:, :, 9]
        # Do not reverse abruptly at a poorly resolved bank decision.
        distance = landing_x-(near+far)*.5
        committed = (x >= near) | (distance >= 0.)
        certainty = torch.where(x >= near, torch.ones_like(x), unit(distance.abs()/.045))
        weight = on_course*unit((landing_x-near+.12)/.15)*opportunity*certainty
    else:
        landing_x = xf
        committed = (x >= near) | (xf >= (near+far)*.5)
        load = unit((pf-.08)/.48)
        weight = active*torch.where(committed, .55+.45*load, load)
    goal = torch.where(committed, torch.maximum(landing_x, far+.060), torch.minimum(landing_x, near-.070))
    reach = REACH*weight*((goal-landing_x)/.10).clamp(-1., 1.)
    return valid, lift, reach, goal


class LeadHead(nn.Module):
    """Frozen deployment branch operating on a base actor evaluated on the same state."""

    def __init__(self, phase, touchdown, scale, arm, *, alpha, tau_s, beta):
        super().__init__()
        if arm not in (*ARMS, "fusion") or not (0 <= alpha <= .5 and 0. < tau_s <= .2):
            raise ValueError("Invalid correction variant or lead calibration")
        scale, beta = [torch.as_tensor(x, dtype=torch.float32) for x in (scale, beta)]
        if (scale.shape != (29,) or beta.shape != (7,) or not torch.isfinite(scale).all()
                or not torch.isfinite(beta).all() or not (scale > 0).all()):
            raise ValueError("Invalid joint scale or ARX coefficients")
        self.register_buffer("scale", scale)
        self.register_buffer("beta", beta)
        self.predictive = arm in ("plan", "lead")
        self.compensate = arm in ("servo", "lead")
        self.alpha = float(alpha)
        self.tau_s = float(tau_s)
        self.phase = phase.eval().requires_grad_(False)
        self.touchdown = touchdown.eval().requires_grad_(False)

    def servo_state(self, obs, target):
        # Last two observations of the 10-frame history. The last recorded action is u[t-1].
        y, previous_y = channel(obs[:, 321:350]), channel(obs[:, 292:321])
        v = channel(obs[:, 611:640])
        last = channel(obs[:, 901:930]*self.scale)
        older = channel(obs[:, 872:901]*self.scale)
        u = channel(target)
        terms = torch.stack((torch.ones_like(y), y, .020*v, y-previous_y, older-y-self.tau_s*v,
                             last-older, u-last), dim=-1)
        forecast = y+(terms*self.beta).sum(-1)
        return forecast, self.alpha*(u-last), u-forecast

    def diagnose(self, obs, base):
        source = obs[:, :997]
        phase = self.phase(source)
        contact = self.touchdown(source)
        valid, lift, request, goal = controls(obs, phase, contact, self.predictive)
        target = base*self.scale + leg_delta(lift, request)
        forecast, advance, lag = self.servo_state(obs, target)
        reach = adjusted_reach(request, advance, lag) if self.compensate else request
        delta = leg_delta(lift, reach)
        action = torch.where(valid, base+delta/self.scale, base)
        return dict(action=action, base=base, phase=phase, contact=contact, valid=valid,
                    lift=lift, request=request, reach=reach, goal=goal, delta=delta,
                    forecast=forecast, advance=advance, lag=lag)

    def forward(self, obs, base):
        return self.diagnose(obs, base)["action"]
