"""Independent unit checks for the first-load and tracking-error gates."""
import numpy as np
import pytest
import torch

from lead_policy import LeadHead, adjusted_reach, channel, controls
from step_policy import PhaseModel, leg_delta
from touchdown_policy import TouchdownModel


def head(arm, **kwargs):
    options = dict(alpha=.5, tau_s=.06, beta=[0., 0., 1., 0., 0., 0., 0.])
    options.update(kwargs)
    return LeadHead(PhaseModel(), TouchdownModel(), torch.ones(29), arm, **options)


def test_alignment_bounds_and_saturation():
    req = torch.tensor([.04, -.04, .065, -.01, 0., .03, .03, .03])
    advance = torch.tensor([.09, -.10, .04, -.05, .1, -.1, .04, .01])
    lag = torch.tensor([.1, -.01, .1, -.06, .01, .1, -.02, .02])
    got = adjusted_reach(req, advance, lag)
    torch.testing.assert_close(got, torch.tensor([.06, -.05, .07, -.015, 0., .03, .03, .04]))
    # The isolated lift cancels from the pitch difference for all admissible corrections.
    lift = torch.full((4, 2), .125)
    delta = leg_delta(lift, got.reshape(-1, 2))
    assert delta.abs().max() < .14
    torch.testing.assert_close(channel(delta), got.reshape(-1, 2))
    torch.testing.assert_close(delta[:, :12].reshape(-1, 2, 6).sum(-1), torch.zeros(4, 2))


def test_servo_history_matches_the_offline_design_matrix():
    from tools.lead_servo import samples

    rng = np.random.default_rng(67)
    state = rng.normal(size=(24, 3, 29)).astype(np.float32)
    history = np.stack([state[i:i+10].transpose(1, 0, 2) for i in range(14)])
    x = np.zeros((14, 999), np.float32)
    x[:, 60:930] = history.reshape(14, -1)
    action = np.ascontiguousarray(state[10:, 2])
    ctrl = dict(indices=[0, 4, 6, 10], scale=[1.]*4, tau_s=.06)
    design = samples(x[:, :997], action, np.arange(1, 15)*10, np.ones(14, bool), ctrl)[:, :, 0]
    beta = rng.normal(size=7).astype(np.float32)
    model = head("lead", beta=beta)
    pred, advance, lag = model.servo_state(torch.from_numpy(x), torch.from_numpy(action))
    expected = design[:, :, 1]+design[:, :, :7]@beta
    np.testing.assert_allclose(pred[:-2], expected, atol=2e-6)
    np.testing.assert_allclose(advance[:-2], .5*design[:, :, 6], atol=1e-6)
    torch.testing.assert_close(pred+lag, channel(torch.from_numpy(action)))


def test_only_predictive_arm_moves_when_time_to_load_is_useful():
    obs = torch.zeros(5, 999)
    obs[:, 930], obs[:, 933] = .8, .73
    obs[:, 934:997].reshape(5, 7, 9)[:, :, 3] = -.6
    obs[:, 997], obs[:, 998] = .1375, .3125
    phase = torch.zeros(5, 2, 6)
    phase[:, :, 2] = .24
    contact = torch.zeros(5, 2, 10)
    contact[:, :, 9] = .28
    contact[0, :, 0] = 1.  # Imminent impact.
    contact[1, :, 5] = 1.  # Useful lead.
    contact[2, :, 8] = 1.  # No contact within the horizon.
    contact[3:, :, 5] = 1.
    phase[3, :, 4] = .9    # Loaded.
    contact[4, :, 9] = .225  # Ambiguous bank.
    valid, lift, reach, _ = controls(obs, phase, contact, True)
    assert valid.all() and (reach[1] > 0).all()
    assert not reach[[0, 2, 3, 4]].any()
    _, fixed_lift, fixed, _ = controls(obs, phase, contact, False)
    torch.testing.assert_close(lift, fixed_lift)
    assert (fixed[0] == fixed[1]).all() and fixed[0].any()


@pytest.mark.parametrize("arm", ["plan", "servo", "lead"])
def test_edge_faults_and_missing_gate_are_exact_bypass(arm):
    actor = head(arm)
    obs = torch.zeros(4, 999)
    obs[:, 930], obs[:, 933] = .8, .73
    obs[:3, 934:997].reshape(3, 7, 9)[:, :, 3] = -.6
    obs[:, 997:] = torch.tensor([[-9., -9.], [.4, .2], [2., 2.2], [.1375, .3125]])
    base = torch.linspace(-2., 2., 116).reshape(4, 29)
    diag = actor.diagnose(obs, base)
    assert not diag["valid"].any() and not diag["delta"].any()
    assert torch.equal(base, diag["action"])


def test_reject_invalid_fit():
    for changes in (dict(alpha=.6), dict(tau_s=-1), dict(beta=[0.]*6), dict(beta=[float("nan")]*7)):
        with pytest.raises(ValueError):
            head("lead", **changes)
