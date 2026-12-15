"""Finite-control-set receding-horizon landing correction on the frozen G1 999-float packet."""
from __future__ import annotations

import torch
from torch import nn

from lead_policy import adjusted_reach, controls
from step_policy import leg_delta
from uncertainty_policy import geometry_discount

# Uncertainty, residual dynamics, finite-control-set MPC.
FACTORS = {
    "lead": (0, 0, 0), "risk": (1, 0, 0), "resid": (0, 1, 0), "mpc": (0, 0, 1),
    "riskresid": (1, 1, 0), "riskmpc": (1, 0, 1), "dynmpc": (0, 1, 1), "horizon": (1, 1, 1),
}
MAX_SLEW = .10
MAX_INNER = .060
PITCH = [0, 3, 4, 6, 9, 10]


def envelopes():
    """20 ms commands. Each row ends at zero and consecutive multipliers differ by <=0.4."""
    return torch.tensor([
        [0., 0., 0., 0., 0., 0., 0., 0.],
        [.35, .35, .35, .15, 0., 0., 0., 0.],
        [.7, .55, .25, 0., 0., 0., 0., 0.],
        [1., .8, .5, .2, 0., 0., 0., 0.],
        [1., 1., 1., .85, .5, .25, 0., 0.],
        [.4, .8, 1., 1., .8, .5, .2, 0.],
        [0., .35, .65, .85, .85, .55, .2, 0.],
    ], dtype=torch.float32)


def response_matrix(kernel):
    """Lower triangular convolution. Row i is the response after command interval i."""
    values = torch.as_tensor(kernel, dtype=torch.float32)
    if tuple(values.shape) != (8, 2) or not torch.isfinite(values).all():
        raise ValueError("Expected eight paired finite ankle/sole responses")
    index = torch.arange(8)
    lag = index[:, None]-index[None, :]
    return values[lag.clamp_min(0)]*(lag >= 0).float().unsqueeze(-1)


def attenuation(radius, support):
    """Smoothly withdraw the two corrections as the interval approaches the size of a bank margin."""
    return support*((.055-radius)/.035).clamp(0., 1.)


class FootMPC(nn.Module):
    """Enumerate 7x7 lift/reach sequences per leg. Future response comes from old intervention pairs."""
    def __init__(self, kernels):
        super().__init__()
        e = envelopes()
        paths = torch.cartesian_prod(torch.arange(len(e)), torch.arange(len(e)))
        a, b = e[paths[:, 0]], e[paths[:, 1]]
        self.register_buffer("lift_basis", a)
        self.register_buffer("reach_basis", b)
        for axis, table in (("lift", a), ("reach", b)):
            response = response_matrix(kernels[axis])
            for j, name in enumerate(("x", "z")):
                self.register_buffer(axis+"_"+name, table @ response[:, :, j].T)
        self.register_buffer("time", .020*torch.arange(1, 9))
        self.register_buffer("ramp", torch.tensor([1., .95, .90, .85, .80, .75, .70, .65]))

    def assess(self, packet, phase, contact, goal, lift, reach, step):
        # Axes: batch, leg, candidate, time. Predictions refer to the unchanged nominal gait.
        a, b = lift[..., None, None], reach[..., None, None]
        dx = a*self.lift_x+b*self.reach_x
        dz = a*self.lift_z+b*self.reach_z
        p = contact[:, :, None, :8]
        landing = contact[:, :, 9:10, None]
        mass = p.sum(-1, keepdim=True)
        eta = ((p*(self.time-.009)).sum(-1, keepdim=True)+.16*(1.-mass)).clamp(.02, .16)
        travel = (self.time/eta).clamp(0., 1.)
        x = phase[:, :, 0:1, None]+travel*(landing-phase[:, :, 0:1, None])+dx
        blend = (self.time/.10).clamp(0., 1.)
        nominal_z = (1.-blend)*phase[:, :, 1:2, None]+blend*phase[:, :, 3:4, None]
        # The 100 ms predictor has no knowledge of the current control decision.
        z = nominal_z*((.16-self.time)/.06).clamp(0., 1.) + dz
        near, far = packet[:, None, None, 997:998], packet[:, None, None, 998:999]
        over = ((x-near+.08)/.08).clamp(0., 1.)*((far+.08-x)/.08).clamp(0., 1.)
        flying = (1.-p.cumsum(-1)).clamp(0., 1.)
        miss = ((goal[..., None, None]-landing).clamp(-.12, .12)-dx)/.05
        clearance = ((.060-z)/.04).clamp_min(0.)
        landing_cost = (p*(miss.square()+.35*(dz/.035).square())).sum(-1)
        obstacle_cost = (.35*self.ramp*flying*over*clearance.square()).sum(-1)
        ql, qr = a*self.lift_basis, b*self.reach_basis
        effort = .010*((ql/.125).square()+(qr/.070).square()).sum(-1)
        # Slew is enforced on the first issued full target against the last held command.
        # A zero correction is always feasible, even if the Base command alone has a large jump.
        first_l, first_r = ql[..., 0], qr[..., 0]
        bias = torch.stack((-.5*first_l-first_r, first_l, -.5*first_l+first_r), dim=-1)
        previous = step[:, :, None, :]
        jump = (previous+bias).abs()
        allowance = previous.abs().clamp_min(MAX_SLEW)
        feasible = (jump <= allowance).all(-1)
        # Remaining correction slew <= 0.4*(.5*.125+.070) by construction.
        change = .008*((jump/MAX_SLEW).square()-(previous/MAX_SLEW).square()).sum(-1)
        cost = landing_cost+obstacle_cost+effort+change
        winner = torch.where(feasible, cost, torch.full_like(cost, 1.e7)).argmin(-1, keepdim=True)
        def chosen(v):
            return v.gather(-1, winner).squeeze(-1)
        return dict(lift=chosen(first_l), reach=chosen(first_r), choice=winner.squeeze(-1),
                    improvement=cost[..., 0]-chosen(cost), feasible=feasible,
                    cost=cost, score=chosen(cost), jump=jump, allowance=allowance)


class HorizonHead(nn.Module):
    def __init__(self, lead, peer, risk, dynamics, kernels, arm):
        super().__init__()
        self.use_risk, self.use_residual, self.use_mpc = FACTORS[arm]
        self.lead = lead
        self.peer = peer
        self.risk = risk
        self.dynamics = dynamics
        self.mpc = FootMPC(kernels)

    def diagnose(self, packet, base):
        obs = packet[:, :997]
        phase = self.lead.phase(obs)
        contact = self.lead.touchdown(obs)
        peer = self.peer(obs)
        radius = self.risk(packet, contact, peer)
        support = geometry_discount(packet)
        weight = attenuation(radius, support) if self.use_risk else torch.ones_like(radius)
        valid, height, intent, goal = controls(packet, phase, contact, True)
        lift, request = height*weight, intent*weight
        scale = self.lead.scale
        target = base*scale+leg_delta(lift, request)
        forecast, advance, lag = self.lead.servo_state(packet, target)
        error = self.dynamics(obs, target)
        adjusted = lag-error if self.use_residual else lag
        reach = adjusted_reach(request, advance, adjusted)
        baseline_step = ((base-packet[:, 901:930])*scale)[:, PITCH].reshape(-1, 2, 3)
        diag = dict(radius=radius, support=support, weight=weight, intent=intent, request=request,
                    contact=contact, phase=phase, goal=goal, forecast=forecast, residual=error,
                    valid=valid, nominal_lift=lift, nominal_reach=reach, previous_step=baseline_step)
        if self.use_mpc:
            plan = self.mpc.assess(packet, phase, contact, goal, lift, reach, baseline_step)
            lift, reach = plan["lift"], plan["reach"]
            diag.update(plan)
        delta = leg_delta(lift, reach)
        action = torch.where(valid, base+delta/scale, base)
        diag.update(lift=lift, reach=reach, action=action, delta=delta)
        return diag

    def forward(self, packet, base):
        return self.diagnose(packet, base)["action"]
