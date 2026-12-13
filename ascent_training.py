"""Straight five-step training courses and reward-only foot support state.

Column parameters are training fixtures. The actor never receives tile indices,
force, absolute position or access to the geometry. All public helpers except
the lazy mjlab builder work on CPU.
"""
from __future__ import annotations

import torch

# One column per course and two distinct rows for the treads.
RISES = (0., .04, .06, .08, 0.)
WEIGHTS = (.10, .16, .30, .31, .13)
TREADS = (.30, .36)
LEAD = 1.0
LENGTH, WIDTH = 9., 2.8
SPAWN = 1.5
NAMES = ("flat", "stairs_4", "stairs_6", "stairs_8", "two_gaps")


def course_boxes(col, row):
    """Return (left, right, top) relative to nominal spawn, in metres."""
    end = LENGTH - SPAWN
    if col == 0:
        return [(-SPAWN, end, 0.)]
    if col == 4:
        width = (.18, .22)[row]
        return [(-SPAWN, 1.1, 0.), (1.1+width, 2.70, 0.), (2.74+width, end, 0.)]
    tread = TREADS[row]
    boxes = [(-SPAWN, LEAD, 0.)]
    for k in range(5):
        boxes.append((LEAD+k*tread, LEAD+(k+1)*tread, RISES[col]*(k+1)))
    boxes.append((LEAD+5*tread, end, RISES[col]*5))
    return boxes


def terrain(seed, *, boxes=course_boxes, weights=WEIGHTS, isolate_decks=False):
    from dataclasses import dataclass
    import mujoco
    import numpy as np
    import mjlab.terrains as mt
    from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

    spacing = 4.8 if isolate_decks else WIDTH

    @dataclass(kw_only=True)
    class Straight(SubTerrainCfg):
        column: int

        def function(self, difficulty, spec, rng):
            body = spec.body("terrain")
            origin = np.array([SPAWN, spacing/2, 0.])
            geoms = []
            for left, right, top in boxes(self.column, round(difficulty)):
                bottom = -1.1 if top < 0 else -1. if not top else 0.
                half_width = WIDTH/2
                if isolate_decks and self.column == 4:
                    half_width = spacing/2 if top < 0 else 1.5
                geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                     pos=[SPAWN+(left+right)/2, spacing/2, (top+bottom)/2],
                                     size=[(right-left)/2, half_width, (top-bottom)/2],
                                     friction=[.92, .005, .0001], contype=1, conaffinity=1)
                geoms.append(TerrainGeometry(geom=geom))
            return TerrainOutput(origin=origin, geometries=geoms)

    return mt.TerrainEntityCfg(terrain_type="generator", terrain_generator=mt.TerrainGeneratorCfg(
        size=(LENGTH, spacing), border_width=0., num_rows=2, num_cols=len(NAMES), seed=seed,
        curriculum=True, sub_terrains={k: Straight(column=i, proportion=weights[i])
                                     for i, k in enumerate(NAMES)}))


def straight_commands(n, device):
    cmd = torch.zeros((n, 4), device=device)
    cmd[:, 0].uniform_(.44, .76)
    cmd[:, 3] = .73
    return cmd


class AscentSupport:
    """Each foot may earn each advance once per episode, even after a retreat."""
    def __init__(self, columns, device):
        self.rise = torch.tensor(RISES, device=device)[columns.long()]
        self.treads = torch.tensor(TREADS, device=device)
        self.dwell = torch.zeros((len(columns), 2), device=device, dtype=torch.long)
        self.best = torch.zeros_like(self.dwell)
        self.last = torch.zeros_like(self.dwell)

    def reset(self, ids):
        self.dwell[ids] = 0
        self.best[ids] = 0
        self.last[ids] = 0

    def observe(self, x, sole_z, loaded, rows, lateral, fell):
        """Two consecutive loaded samples on the same tread, no credit for a collision alone."""
        width = self.treads[rows.long()].unsqueeze(1)
        rise = self.rise.unsqueeze(1)
        active = (rise > 0) & (lateral.abs()[:, None] < .9) & ~fell[:, None]
        # +1 cm beyond the leading edge. Level 6 is the upper platform.
        index = (1 + torch.floor((x-LEAD-.01) / width)).long().clamp(0, 6)
        high = sole_z >= (index.clamp_max(5)*rise - .035)
        ok = active & loaded & high & (index > 0)
        self.dwell = torch.where(ok, torch.where(self.last == index, self.dwell+1, 1), 0)
        self.last = index
        new = (self.dwell >= 2) & (index > self.best)
        old_pair = self.best.amin(dim=1)
        self.best = torch.where(new, index, self.best)
        pair = self.best.amin(dim=1)
        first = (old_pair == 0) & (pair > 0)
        summit = (old_pair < 6) & (pair == 6)
        # Penalize deficient swing clearance only close to an upcoming riser.
        next_index = torch.ceil((x-LEAD) / width).clamp_min(0)
        edge_distance = LEAD + next_index*width - x
        near = active & ~loaded & (next_index < 5) & (edge_distance <= .14)
        low = ((next_index+1)*rise + .03 - sole_z).clamp(0, .12)
        clearance = (near * low / .12).sum(1)
        reward = (7.*new.sum(1) + 9.*(pair > old_pair) + 10.*summit
                  - 1.8*clearance - active[:, 0]*lateral.abs().clamp_max(.8))
        return reward, torch.stack([new.sum(), first.sum(), summit.sum(), near.sum()])
