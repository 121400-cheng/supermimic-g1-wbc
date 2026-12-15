"""Causal first-load forecasts for a currently unloaded G1 foot."""

import torch
from torch import nn

from step_policy import LOAD_N as LOAD_N, PHASE_INPUT, features

HORIZON_MS = 160
BIN_MS = 20
NO_LOAD = HORIZON_MS // BIN_MS


class TouchdownModel(nn.Module):
    """Return [B, 2, 10] for left/right feet. Each foot uses the same mirrored encoder.

    Columns 0..7 predict first support >= 20 N in (0, 20] ... (140, 160] ms.
    Column 8 is the probability of no support within the window. Column 9
    estimates ankle X at first support relative to the current pelvis X, in metres,
    conditional on a load event. Ignore predictions for already loaded feet.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(PHASE_INPUT))
        self.register_buffer("spread", torch.ones(PHASE_INPUT))
        self.net = nn.Sequential(nn.Linear(PHASE_INPUT, 128), nn.SiLU(),
                                 nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 10))

    def logits(self, x):
        return self.net(((x - self.center) / self.spread).clamp(-6., 6.))

    @staticmethod
    def decode(logits):
        return torch.cat((torch.softmax(logits[..., :9], dim=-1), .20 * logits[..., 9:10]), dim=-1)

    def forward(self, obs):
        return self.decode(self.logits(features(obs)))
