"""Bounded first-load transition model for the existing Horizon vertical response."""
import torch
from torch import nn


STATES = ("early_swing", "late_swing", "first_load_bin", "after_first_load")


class ContactSwitch(nn.Module):
    """Shared vertical gain. Each leg uses its original 20 ms first-load probabilities only."""

    def __init__(self, report):
        super().__init__()
        gains = torch.tensor(report["gains"], dtype=torch.float32)
        if (report["states"] != list(STATES) or gains.shape != (4,) or not torch.isfinite(gains).all()
                or not (1 >= gains[0] >= gains[1] >= gains[2] >= gains[3] >= 0)):
            raise ValueError("Invalid ordered contact gains")
        self.register_buffer("gains", gains)
        self.register_buffer("early", torch.arange(8) < 4)

    def forward(self, packet, phase, contact):
        # Prefix probability through the previous bin. A pulse can persist into the load bin.
        onset = contact[..., :8]
        cumulative = onset.cumsum(dim=-1)
        prior = (cumulative-onset).clamp(0., 1.)
        free = (1.-cumulative).clamp(0., 1.)
        air = torch.where(self.early, self.gains[0], self.gains[1])
        return (free*air+onset*self.gains[2]+prior*self.gains[3]).clamp(0., 1.)
