"""Offline foothold supervision. No force, absolute pose or course index enters the policy."""
from __future__ import annotations

import math

import torch

import ascent_training as ascent

WEIGHTS = (.10, .10, .18, .22, .40)
WIDTHS = (.18, .26)
GAP_VX = (.69, .93)
SLOTS = 32
TICKS = 10
DWELL = 20
# Include the first lip in the deck as in native mj_ray at x=1.10 m.
# The float32 Warp ray and box transforms round in different coordinate frames.
LIP_OVERLAP_M = 2.e-6


def openings(width):
    """Endpoints in the same frame as the three deck boxes of the deployment simulation."""
    return ((1.10, 1.10 + width), (2.50 + width, 2.54 + 2*width))


def course_boxes(col, row):
    if col != 4:
        return ascent.course_boxes(col, row)
    (a, b), (c, d) = openings(WIDTHS[row])
    return [(-ascent.SPAWN, a, 0.), (b, c, 0.), (d, ascent.LENGTH-ascent.SPAWN, 0.),
            (a, b, -1.), (c, d, -1.)]


def commands(columns):
    cmd = ascent.straight_commands(len(columns), columns.device)
    fast = torch.empty_like(cmd[:, 0]).uniform_(*GAP_VX)
    cmd[:, 0] = torch.where(columns == 4, fast, cmd[:, 0])
    return cmd


def isolated_boxes(col, row):
    """Full bottom under three decks. Match the lateral, entry and exit edges in SIL."""
    if col != 4:
        return ascent.course_boxes(col, row)
    (a,b),(c,d) = openings(WIDTHS[row])
    return [(-1., a+LIP_OVERLAP_M, 0.), (b, c, 0.), (d, 6.54+2*WIDTHS[row], 0.),
            (-ascent.SPAWN, ascent.LENGTH-ascent.SPAWN, -1.)]


def sensor_config():
    """Store force, position and normal together, at the 10 pre-integration states."""
    from dataclasses import dataclass
    from mjlab.sensor.contact_sensor import ContactSensor, ContactSensorCfg, ContactMatch

    @dataclass(kw_only=True)
    class HistoryCfg(ContactSensorCfg):
        def build(self):
            return ContactHistory(self)

    class ContactHistory(ContactSensor):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.frames = []

        def update(self, dt):
            super().update(dt)
            if dt == 0:
                return
            if dt != .002 or len(self.frames) >= TICKS:
                raise RuntimeError("Expected ten 2 ms contact samples")
            data = self.data
            self.frames.append(torch.stack((data.force[..., 0], data.normal[..., 0],
                                            data.normal[..., 2], data.pos[..., 0],
                                            data.pos[..., 2], data.found), dim=-1))

        def take(self):
            if len(self.frames) != TICKS:
                raise RuntimeError("Incomplete contact samples")
            result = torch.stack(self.frames, dim=1).reshape(-1,TICKS,2,SLOTS,6)
            self.frames.clear()
            return result

    return HistoryCfg(
        name="foot_patches",
        primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
                             entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force","normal","pos","found"), reduce="maxforce", num_slots=SLOTS)


def loads(patches, origins):
    """Normals point foot to terrain. Keep vertical normal force separate from wall contact."""
    force, nx, nz, x, z, found = patches.unbind(-1)
    active = (force > 0) & (found > 0)
    x = x - origins[:, None, None, 0:1]
    z = z - origins[:, None, None, 2:3]
    wall = (active & (nx.abs() > math.sqrt(.5))).any(-1)
    fz = torch.where(active & (-nz > math.sqrt(.5)) & (z > -.05), -nz*force, 0.)
    total = fz.sum(-1)
    support = (fz*x).sum(-1)/total.clamp_min(1e-6)
    return wall, total, support


def consecutive(mask, previous):
    """Longest run and trailing run, including support spanning a policy boundary."""
    k = torch.arange(1, TICKS+1, device=mask.device)[None, :, None, None]
    last_miss = torch.where(mask, -previous[:, None], k).cummax(1).values
    durations = k-last_miss
    return durations.amax(1), durations[:, -1]


class GapSupport:
    """Reward stable landings once per foot, without giving the policy privileged terrain."""
    fields = ("gap_samples", "gap_ticks", "wall_ticks", "wall_intervals", "first_support",
              "second_support", "visible_samples", "hidden_wall_intervals", "truncated_slots",
              "applied_reward")

    def __init__(self, columns, mode):
        if mode not in ("contact", "control"):
            raise ValueError("Unknown foothold condition")
        self.mode = mode
        self.gap = columns == 4
        self.bounds = torch.tensor([openings(w) for w in WIDTHS], device=columns.device)
        self.dwell = columns.new_zeros((len(columns), 2, 2), dtype=torch.long)
        self.earned = torch.zeros_like(self.dwell, dtype=torch.bool)
        self.total = dict.fromkeys(self.fields, 0)
        self.interval = torch.zeros(len(self.fields), device=columns.device)
        self.samples = 0

    def reset(self, ids):
        self.dwell[ids] = 0
        self.earned[ids] = False

    def observe(self, patches, origins, rows, ankle_x, sole_z, fell, scan):
        wall, fz, support = loads(patches, origins)
        near, far = self.bounds[rows.long()].unbind(-1)
        # Slots indexed by environment, physical step, foot and opening.
        active = self.gap & ~fell
        stable = (active[:, None, None] & (fz >= 20) & ~wall)
        on_deck = (support[..., None] >= far[:, None, None, :] + .03)
        on_deck[..., 0] &= (support < near[:, 1, None, None] - .03)
        longest, self.dwell = consecutive(stable[..., None] & on_deck, self.dwell)
        old = self.earned.all(dim=1)
        new = (longest >= DWELL) & ~self.earned
        self.earned |= new
        crossed = self.earned.all(dim=1) & ~old

        # A foot at the lip may still carry a load on its heel or toe.
        # Penalize low feet inside the void even during that transfer.
        over = ((ankle_x[..., None] > near[:, None]) &
                (ankle_x[..., None] < far[:, None])).any(-1)
        clearance = ((.065 - sole_z)/.10).clamp(0., 1.5)
        hits = self.gap[:, None] & wall.any(-1)
        duration = hits.sum(1)
        award = (10.*new.sum((1,2)) + 16.*crossed.sum(1)
                 - 2.0*(clearance * over).sum(1) - 2.*(duration > 0) - .3*duration)
        reward = torch.where(self.gap & (self.mode == "contact"), award, 0.)
        visible = self.gap & (scan < -.35).any(1)
        count = self.gap.sum()
        self.interval += torch.stack((count, TICKS*count, duration.sum(), (duration>0).sum(),
                                      crossed[:, 0].sum(), crossed[:, 1].sum(), visible.sum(),
                                      ((duration>0) & ~hits[:, -1]).sum(),
                                      (patches[..., 5].amax(-1) > SLOTS).sum(), reward.sum()))
        self.samples += len(rows)
        return reward

    def flush(self):
        values = self.interval.tolist()
        self.interval.zero_()
        record = dict(zip(self.fields, [int(v) for v in values[:-1]]+[values[-1]]))
        if record["truncated_slots"] or not math.isfinite(record["applied_reward"]):
            raise RuntimeError("Incomplete foot patch history or nonfinite reward")
        for k,v in record.items():
            self.total[k] += v
        return record

    def report(self):
        return dict(schema=1, mode=self.mode, policy_samples=self.samples, slots=SLOTS,
                    dwell_ticks=DWELL, **self.total)
