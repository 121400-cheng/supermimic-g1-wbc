"""G1 first-load X error radius, conditional on an unloaded foot landing within 160 ms."""

import torch
from torch import nn

from step_policy import PITCH, bounds

FEATURES = ("x_disagreement", "time_total_variation", "time_dispersion", "no_load",
            "expected_horizon", "action_change", "body_tilt", "body_rotation",
            "gap_visible", "support_deficit", "edge_displacement", "clipped_entry")


def geometry(packet):
    """Causal scan quality proxies. The 999-wide packet carries no validity bitmap."""
    scan = packet[:, 934:997]
    visible, raw_near, raw_far = bounds(scan)
    near, far = packet[:, 997:998], packet[:, 998:999]
    shift = torch.maximum((near - raw_near).abs(), (far - raw_far).abs())
    valid = visible & (near < far) & (shift <= .35)
    stripe = scan.reshape(-1, 7, 9)[:, 1:6]
    low = (stripe < -.38).float().sum(1)
    high = (stripe > -.18).float().sum(1)
    # Count overruled returns inside the depression and on the first exit column.
    # A zero-filled occlusion in a depression conflicts with the local majority.
    depressed = (low >= 3).float()
    exit_column = torch.cat((depressed[:, :1] * 0, depressed[:, :-1]), dim=1) * (1 - depressed)
    missed = torch.maximum(depressed * (5 - low), exit_column * (5 - high)).amax(1, keepdim=True)
    present = valid.float()
    return (present, present * (missed / 2).clamp(0., 1.),
            present * (shift / PITCH).clamp(0., 2.), present * (raw_near <= -.30).float())


def geometry_discount(packet):
    """Heuristic [B,1] multiplier, separate from the statistical ankle X interval."""
    valid, weak, shift, clipped = geometry(packet)
    return valid * (1 - .4 * weak) * (1 - .5 * clipped) * (1 - .5 * shift).clamp(0., 1.)


def risk_features(packet, contact, peer):
    """Symmetric across model order, with one row per foot."""
    p, q = contact[..., :9], peer[..., :9]
    mix = .5 * (p + q)
    bins = mix.new_tensor([.125, .25, .375, .5, .625, .75, .875, 1., 1.])
    change = (packet[:, 901:913] - packet[:, 872:884]).abs().reshape(-1, 2, 6).mean(-1)
    local = ((contact[..., 9] - peer[..., 9]).abs() / .02,
             .5 * (p - q).abs().sum(-1), 1 - mix.square().sum(-1), mix[..., 8],
             (mix * bins).sum(-1), change)
    shared = (packet[:, 27:29].abs().sum(1, keepdim=True) / .2,
              packet[:, 57:60].abs().mean(1, keepdim=True), *geometry(packet))
    return torch.stack((*local, *(v.expand(-1, 2) for v in shared)), dim=-1).clamp(0., 6.)


class UncertaintyModel(nn.Module):
    """One nonnegative radius [B,2] in metres around either seed's predicted ankle X.

    Fitted against the larger absolute residual of the two fixed predictors.
    This is an empirical interval for first-load X, with no guarantee on a
    different course, on hardware, or for estimated bank positions.
    """

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.full((len(FEATURES),), .002))
        self.intercept = nn.Parameter(torch.tensor(.005))
        self.register_buffer("offset", torch.tensor(0.))

    def radius(self, features):
        return (self.intercept + (features * self.weights).sum(-1) + self.offset).clamp_min(0.)

    def forward(self, packet, contact, peer):
        return self.radius(risk_features(packet, contact, peer))
