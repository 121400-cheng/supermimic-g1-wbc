"""Causal first-command PD demand screen for the six simulated pitch axes."""
import torch
from torch import nn

PITCH = (0, 3, 4, 6, 9, 10)
LIMITS = (88., 139., 50.) * 2


class TorqueGuard(nn.Module):
    """Apply the same uncertainty allowance to the baseline and every candidate."""

    def __init__(self, report):
        super().__init__()
        if report["schema"] != 1 or tuple(report["indices"]) != PITCH or tuple(report["limit_nm"]) != LIMITS:
            raise ValueError("Unexpected relay pitch configuration")
        self.register_buffer("indices", torch.tensor(PITCH, dtype=torch.long))
        for name in ("scale", "kp", "kd", "limit_nm", "error_nm"):
            values = torch.tensor(report[name], dtype=torch.float32)
            if values.shape != (6,) or not torch.isfinite(values).all() or not (values > 0).all():
                raise ValueError(f"Invalid {name}")
            self.register_buffer(name, values.reshape(1, 2, 1, 3))
        self.lag = float(report["lag_s"])
        self.brake = float(report["brake_s"])
        self.play = float(report["play_rad"])
        if (self.lag, self.brake, self.play) != (.020, .004, .002):
            raise ValueError("Unknown lag or backlash assumptions")

    def forward(self, packet, base, bias):
        # Joint positions in the history and scaled actions share the same default offset.
        def axes(x):
            return x.index_select(1, self.indices).reshape(-1, 2, 1, 3)

        q = axes(packet[:, 321:350])
        dq = axes(packet[:, 611:640])
        now = self.kp * (axes(base)*self.scale-q) - self.kd*dq
        later = now - self.kp*(self.lag*dq)
        reserve = self.error_nm + self.kp*(self.play+self.brake*dq.abs())
        budget = (self.limit_nm-reserve).clamp_min(0.)
        delta = self.kp*bias
        # Test both endpoints separately. An already excessive request cannot grow at either one.
        a = (now+delta).abs() <= torch.maximum(now.abs(), budget)
        b = (later+delta).abs() <= torch.maximum(later.abs(), budget)
        return (a & b).all(dim=-1) | (bias == 0).all(dim=-1)
