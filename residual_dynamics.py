"""Mirrored, causal correction to the frozen Lead hip/ankle pitch forecast."""
from __future__ import annotations

import torch
from torch import nn

MAX_RAD = .060
TAU_S = .06366197723857772  # Kd/Kp in the frozen joint configuration
SCALE = (.5475464463233948, .3506614565849304, .5475464463233948, .3506614565849304,
         .4385773241519928, .4385773241519928) * 2
WIDTH = 3*(6 + 3*12) + 5*12


class ResidualDynamics(nn.Module):
    """Return two additive 40 ms residuals in radians, one per leg.

    obs uses the original 997-wide observation. target is the current 29-joint
    command relative to the default pose, already scaled, before compensation.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(SCALE))
        # Gravity is polar, angular velocity is axial. Swap the two leg blocks
        # and reverse the signs of roll/yaw channels for the right-leg view.
        order = list(range(6))
        for start in (6, 18, 30):
            order.extend(range(start+6, start+12))
            order.extend(range(start, start+6))
        sign = [1, -1, 1, -1, 1, -1] + [1, -1, -1, 1, 1, -1]*6
        self.register_buffer("order", torch.tensor(order))
        self.register_buffer("sign", torch.tensor(sign, dtype=torch.float32))
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("spread", torch.ones(WIDTH))
        self.register_buffer("limits", torch.tensor([.030, MAX_RAD]))
        self.net = nn.Sequential(nn.Linear(WIDTH, 112), nn.SiLU(), nn.Linear(112, 64), nn.SiLU(),
                                 nn.Linear(64, 2))

    def features(self, obs, target):
        """Three 50 Hz frames, target increments and PD error in angle units."""
        g = obs[:, 21:30].reshape(-1, 3, 3)
        gyro = obs[:, 51:60].reshape(-1, 3, 3)
        q, v, previous = [obs[:, end-87:end].reshape(-1, 3, 29)[:, :, :12] for end in (350, 640, 930)]
        previous = previous*self.scale
        frame = torch.cat((g, gyro, q, v, previous), dim=2)
        # The last previous-action slot contains the held target from t-1.
        error = previous[:, 2]-q[:, 2]-TAU_S*v[:, 2]
        current = target[:, :12]
        extra = torch.stack((current, current-previous[:, 2], error,
                             .020*(v[:, 2]-v[:, 1]), q[:, 2]-q[:, 1]-.020*v[:, 2]), dim=1)
        reflected = frame.index_select(2, self.order)*self.sign
        right = torch.cat((extra[:, :, 6:], extra[:, :, :6]), dim=2)*self.sign[6:18]
        return torch.stack((torch.cat((frame.flatten(1), extra.flatten(1)), dim=1),
                            torch.cat((reflected.flatten(1), right.flatten(1)), dim=1)), dim=1)

    def corrections(self, x):
        """20 ms auxiliary and 40 ms deployed outputs. Scaling bounds each correction."""
        z = ((x-self.center)/self.spread).clamp(-6., 6.)
        return self.limits*torch.tanh(.5*self.net(z))

    def forward(self, obs, target):
        return self.corrections(self.features(obs, target))[:, :, 1]
