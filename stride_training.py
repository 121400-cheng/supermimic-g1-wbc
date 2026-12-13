"""One-shot swing and support targets for paired double gaps. Training supervision only."""
from __future__ import annotations

import math
import torch

from foothold_training import loads
from loco4d_policy import gap_route


class StrideTargets:
    """A leading swing crosses each near edge once. A wall hit disqualifies later clean bonuses."""
    fields = ("routed_samples", "off_course_samples", "route_flips", "takeoffs", "close_support",
              "high_swings", "clean_landings", "plan_reward")

    def __init__(self, gap_support):
        self.support = gap_support
        self.gap = gap_support.gap
        self.departed = torch.zeros_like(gap_support.earned[:, 0])
        self.landed = torch.zeros_like(self.departed)
        self.touched = torch.zeros_like(self.gap)
        self.last_route = torch.zeros_like(self.gap)
        self.seen = torch.zeros_like(self.gap)
        self.interval = torch.zeros(len(self.fields), device=self.gap.device)
        self.total = dict.fromkeys(self.fields, 0)
        self.samples = 0

    def reset(self, ids):
        for buffer in (self.departed, self.landed, self.touched, self.last_route, self.seen):
            buffer[ids] = False

    def observe(self, patches, origins, rows, before_x, before_z, ankle_x, sole_z, fell, noisy_scan):
        wall, fz, _ = loads(patches, origins)
        return self.score(rows, before_x, before_z, ankle_x, sole_z, fell, noisy_scan,
                          wall.any(dim=(1, 2)), fz[:, -1])

    def score(self, rows, before_x, before_z, ankle_x, sole_z, fell, noisy_scan, hit, load):
        # Positions bracket the 20 ms action. Load is from the final pre-integration sample.
        selected = gap_route(noisy_scan).squeeze(-1)
        changed = self.seen & (selected != self.last_route)
        self.seen.fill_(True)
        self.last_route.copy_(selected)
        self.touched |= hit & self.gap
        live = self.gap & ~fell & ~self.touched
        near = self.support.bounds[rows.long(), :, 0][:, None, :]
        dx = ankle_x - before_x
        crosses = ((before_x[..., None] <= near) & (ankle_x[..., None] > near)
                   & (dx[..., None] > .020) & (load[..., None] < 20.))
        first = ~self.departed & crosses.any(1) & self.gap[:, None]
        self.departed |= first
        valid = first[:, None] & crosses & live[:, None, None]
        fraction = ((near - before_x[..., None]) / dx.clamp_min(1.e-5)[..., None]).clamp(0., 1.)
        height = torch.lerp(before_z[..., None], sole_z[..., None], fraction)
        # Prioritize clearance *at* the lip. A high apex well before it can still lead to scuffing.
        clearance = ((height - .025) / .055).clamp(0., 1.)
        support_distance = near - ankle_x.flip(1)[..., None]
        loaded = load.flip(1)[..., None] >= 20.
        close = loaded & (support_distance >= .03) & (support_distance <= .11)
        placement = loaded * (1. - (support_distance - .07).abs() / .11).clamp(0.,1.)
        # First crossing only, capped across the two feet even for simultaneous jumps.
        bonus = (valid * (8.*clearance + 6.*placement)).amax(1).sum(1)
        stable = self.support.earned.all(1) & self.departed
        fresh = stable & ~self.landed & live[:, None]
        self.landed |= stable
        reward = bonus + 24.*fresh.sum(1)
        self.interval += torch.stack((selected.sum(), (selected & ~self.gap).sum(), changed.sum(),
                                      first.sum(), (valid & close).any(1).sum(),
                                      (valid & (height >= .06)).any(1).sum(), fresh.sum(), reward.sum()))
        self.samples += len(rows)
        return reward

    def flush(self):
        values = self.interval.tolist()
        self.interval.zero_()
        row = dict(zip(self.fields, [int(x) for x in values[:-1]] + [values[-1]], strict=True))
        if not math.isfinite(row["plan_reward"]):
            raise RuntimeError("Nonfinite stride shaping")
        for k,v in row.items():
            self.total[k] += v
        return row

    def report(self):
        return dict(schema=1, policy_samples=self.samples, **self.total)
