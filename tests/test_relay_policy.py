"""Boundary tests for Relay and the opt-in protected request."""
from pathlib import Path
import json

import pytest
import torch

from horizon_policy import FootMPC, HorizonHead
from lead_policy import LeadHead
from relay_policy import FACTORS, RelayHead, bias_for, choose, committed, vertical_cost
from residual_dynamics import ResidualDynamics
from step_policy import PhaseModel
from touchdown_policy import TouchdownModel
from uncertainty_policy import UncertaintyModel

ROOT = Path(__file__).resolve().parents[1]/"review"


def config(name):
    return json.loads((ROOT/"g1-relay"/(name+".json")).read_bytes())


def kernels():
    return json.loads((ROOT/"g1-horizon/impulse.json").read_bytes())["kernel"]


def test_first_lift_priority_and_feasibility():
    cost = torch.tensor([[[0., 0., .5, .9, 1.], [0., 0., .500001, .5, 1.]]])
    feasible = torch.tensor([[[True, False, True, True, False], [True]*5]])
    lifts = torch.tensor([[[0., .08, .03, .05, .09], [0., .02, .07, .07, .03]]])
    assert choose(cost, feasible, lifts, False).flatten().tolist() == [0, 0]
    assert choose(cost, feasible, lifts, True).flatten().tolist() == [3, 2]
    feasible[..., 1:] = False
    assert not choose(cost, feasible, lifts, True).any()


def test_disputed_bank_and_committed_crossing():
    packet = torch.zeros(2, 999)
    packet[:, -2:] = torch.tensor([.2, .6])
    phase = torch.zeros(2, 2, 6)
    phase[1, 0, 0] = .21
    contact = torch.full((2, 2, 10), .41)
    peer = contact.clone()
    peer[:, 0, 9] = .39
    assert committed(packet, phase, contact, peer).tolist() == [[False, True], [True, True]]


def test_vertical_term_is_exact_difference():
    mpc = FootMPC(kernels())
    x = torch.zeros(1, 999)
    x[0, -2:] = torch.tensor([-.2, .45])
    phase = torch.zeros(1, 2, 6)
    contact = torch.zeros(1, 2, 10)
    contact[:, :, 2] = 1.
    lift, reach = torch.full((1, 2), .07), torch.full((1, 2), -.03)
    one = torch.ones(1, 2, 8)
    assert not vertical_cost(mpc, x, phase, contact, lift, reach, one).any()
    gain = .2*one
    diff = vertical_cost(mpc, x, phase, contact, lift, reach, gain)
    assert not diff[..., 0].any()
    dz = .07*mpc.lift_z-.03*mpc.reach_z
    def direct(z):
        clearance = torch.relu((.06-z)/.04)
        return .35*((z[:, 2]/.035).square()+clearance[:, 0].square()+.95*clearance[:, 1].square())
    torch.testing.assert_close(diff[0, 0], direct(dz*.2)-direct(dz))


def test_pitch_basis_sign_and_common_rotation():
    lift = torch.tensor([.04, .125, 0.])
    reach = torch.tensor([.07, -.07, 0.])
    v = bias_for(lift, reach)
    torch.testing.assert_close(v[:, 1], lift)
    torch.testing.assert_close((v[:, 2]-v[:, 0])/2., reach)
    torch.testing.assert_close(v.sum(1), torch.zeros_like(lift))


@torch.inference_mode()
def test_no_intervention_and_reference_equivalence():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(54)
        scale = torch.ones(29)
        scale[:12] = ResidualDynamics().scale
        lead = LeadHead(PhaseModel(), TouchdownModel(), scale, "lead",
                        alpha=.4, tau_s=.06, beta=[0., 0., .6, 0., 0., 0., 0.])
        frozen = HorizonHead(lead, TouchdownModel(), UncertaintyModel(), ResidualDynamics(), kernels(), "horizon")
        obs = torch.randn(12, 999)*.01
        obs[:, -2:] = -9.
        base = torch.randn(12, 29)
        for arm in FACTORS:
            candidate = RelayHead(frozen, config("contact"), config("torque"), arm)
            assert torch.equal(candidate(obs, base), base)
        reference = RelayHead(frozen, config("contact"), config("torque"), "horizon")
        obs[:, -2:] = torch.tensor([.12, .4])
        obs[:, 930:934] = torch.tensor([.8, .0, .0, .73])
        obs[:, 934:997].view(-1, 7, 9)[:, :, 3:6] = -.8
        torch.testing.assert_close(reference(obs, base), frozen(obs, base), rtol=0, atol=0)
        with pytest.raises(KeyError):
            RelayHead(frozen, config("contact"), config("torque"), "missing")
