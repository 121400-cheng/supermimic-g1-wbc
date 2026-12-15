"""Independent scalar cost, convolution, slew, and fallback checks for the exported planning law."""
from itertools import product

import numpy as np
import pytest
import torch

from horizon_policy import FACTORS, FootMPC, HorizonHead, attenuation, envelopes, response_matrix
from lead_policy import LeadHead
from residual_dynamics import ResidualDynamics
from step_policy import PhaseModel
from touchdown_policy import TouchdownModel
from uncertainty_policy import UncertaintyModel


def kernels():
    x = np.arange(1, 9)
    return {"lift": np.stack((-.001*x, .006*x), axis=1),
            "reach": np.stack((.009*x, -.002*x), axis=1)}


def scenario():
    packet = torch.zeros(1, 999)
    packet[0, -2:] = torch.tensor([.2, .5])
    phase = torch.tensor([[[.1, .02, .0, .04, 0., 0.], [.1, .03, .0, .05, 0., 0.]]])
    load = torch.tensor([[[.0, .0, .1, .0, .2, .2, .3, .1, .1, .37],
                          [.0, .0, .0, .0, .2, .2, .1, .1, .4, .55]]])
    return (packet, phase, load, torch.tensor([[.56, .16]]), torch.tensor([[.12, .1]]),
            torch.tensor([[.067, -.065]]), torch.tensor([[[-.06, .04, .05], [.12, -.04, -.02]]]))


def test_finite_control_set_independent_cost_and_selection():
    args = scenario()
    plan = FootMPC(kernels()).assess(*args)
    packet, phase, load, goal, lift, reach, step = (x.numpy()[0].astype(float) for x in args)
    assert plan["choice"].shape == (1, 2)
    for foot in range(2):
        history, p, landing = phase[foot], load[foot, :8], load[foot, 9]
        seconds = .02*np.arange(1, 9)
        eta = np.clip(p @ (seconds-.009)+(1-p.sum())*.16, .02, .16)
        costs = []
        for k, (a, b) in enumerate(product(envelopes().numpy().astype(float), repeat=2)):
            lq, rq = lift[foot]*a, reach[foot]*b
            # Direct 1-D convolutions rather than the precomputed 49-candidate matrices.
            dx, dz = (np.convolve(lq, kernels()["lift"][:, axis])[:8]
                      + np.convolve(rq, kernels()["reach"][:, axis])[:8] for axis in (0, 1))
            x = np.interp(seconds, [0, eta], [history[0], landing])+dx
            z = np.interp(seconds, [0, .10, .16], [history[1], history[3], 0])+dz
            above = np.interp(x, [packet[-2]-.08, packet[-2], packet[-1], packet[-1]+.08],
                              [0, 1, 1, 0], left=0., right=0.)
            miss = (np.clip(goal[foot]-landing, -.12, .12)-dx)/.05
            land = p @ (miss**2+.35*(dz/.035)**2)
            obstacle = sum(.35*(1-.05*j)*(1-sum(p[:j+1]))*above[j]*(max(.06-z[j], 0)/.04)**2
                           for j in range(8))
            effort = .01*sum((lq/.125)**2+(rq/.07)**2)
            bias = np.array([-.5*lq-rq, lq, -.5*lq+rq])
            jump = step[foot]+bias[:, 0]
            change = .008*(jump @ jump-step[foot] @ step[foot])/.1**2
            cost = land+obstacle+effort+change
            legal = np.all(abs(jump) <= np.maximum(.10, abs(step[foot]))+1e-8)
            assert bool(plan["feasible"][0, foot, k]) == legal
            assert plan["cost"][0, foot, k].item() == pytest.approx(cost, abs=4e-6)
            costs.append(cost if legal else np.inf)
        assert plan["choice"][0, foot] == np.argmin(costs)
        assert np.isfinite(costs[0]) and not np.isfinite(costs).all()
        assert plan["improvement"][0, foot] >= 0


def test_causal_impulse_and_terminal_hold():
    kernel = kernels()["lift"]
    response = response_matrix(kernel)
    assert not torch.triu(response[:, :, 0], diagonal=1).any()
    np.testing.assert_allclose(response[:, 0], kernel, atol=1e-8)
    for bad in (kernel[1:], np.full((8, 2), np.nan), np.zeros((8, 3))):
        with pytest.raises(ValueError):
            response_matrix(bad)
    basis = envelopes()
    assert not basis[:, -1].any() and basis.min() == 0 and basis.max() == 1
    for left, right in product(basis, repeat=2):
        for sign in (-1, 1):
            knee, pitch = .125*left, -.5*.125*left+sign*.07*right
            assert max(knee.diff().abs().max(), pitch.diff().abs().max()) <= .060


def test_slew_and_ties_allow_unchanged_base():
    args = list(scenario())
    args[-1] = torch.full_like(args[-1], .24)
    plan = FootMPC(kernels()).assess(*args)
    assert plan["feasible"][..., 0].all()
    assert not plan["lift"].any() and not plan["reach"].any()
    args[4].zero_()
    args[5].zero_()
    plan = FootMPC(kernels()).assess(*args)
    assert not plan["choice"].any()


def test_radius_attenuation_is_bounded_monotone():
    radius = torch.tensor([[.010, .020, .0375, .055, .100]])
    for support in (0., .4, 1.):
        expected = torch.tensor([[1., 1., .5, 0., 0.]])*support
        torch.testing.assert_close(attenuation(radius, torch.tensor(support)), expected)


@torch.inference_mode()
def test_every_arm_bypasses_an_invalid_edge():
    lead = LeadHead(PhaseModel(), TouchdownModel(), torch.ones(29), "lead",
                    alpha=.5, tau_s=.06, beta=[0., 0., 1., 0., 0., 0., 0.])
    packet = torch.zeros(3, 999)
    base = torch.linspace(-1., 1., 87).reshape(3, 29)
    packet[:, 997:999] = torch.tensor([[0., 0.], [.5, .2], [0., 0.]])
    assert set(FACTORS.values()) == set(product((0, 1), repeat=3))
    for arm in FACTORS:
        model = HorizonHead(lead, TouchdownModel(), UncertaintyModel(), ResidualDynamics(), kernels(), arm)
        output = model.diagnose(packet, base)
        assert not output["valid"].any() and torch.equal(output["action"], base)
        assert not output["delta"].any()
