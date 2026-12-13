"""Diagnose a logged G1 gap trial without changing the controller or simulation.

Usage: python -m cpp_deploy.gap_diagnostics path/to/trial.csv
For a different course, pass --gap NEAR_X FAR_X once per opening.

Each landing starts a contiguous run of upward contact load >= 1 N. The first
sample can already be loaded. The landing position is the normal-load-weighted
contact x at onset. Other positions use the ankle and the fixed sole offset.
An ankle over an opening can still have toe or heel support. A low ankle can
trip the drop criterion long before a foot touches the pit floor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_GAPS = ((1.10, 1.36), (2.76, 3.06))
SIDES = ("left", "right")
FAIL_FLAGS = ("fail_height", "fail_tilt", "fail_drop")
FOOT_FIELDS = ("ankle_x", "sole_z", "support", "support_x", "support_fz", "pit", "wall")


def nearest_edge(x, gaps):
  """Return the closest edge along world x. Negative margin means over the opening."""
  gaps = np.asarray(gaps, dtype=float)
  index = int(np.argmin(np.abs(gaps - x)))
  gap, edge = divmod(index, 2)
  a, b = gaps[gap]
  edge_x = float(gaps[gap, edge])
  distance = abs(float(x) - edge_x)
  return {
    "gap": gap + 1,
    "edge": "near" if edge == 0 else "far",
    "edge_x_m": edge_x,
    "edge_distance_m": distance,
    "signed_margin_m": -distance if a < x < b else distance,
  }


def _foot(data, side, gaps):
  x, z, support, support_x, fz, pit, wall = (data[f"{side}_{name}"] for name in FOOT_FIELDS)
  loaded = support.astype(bool)

  def sample(i):
    return {
      "t_s": float(data["t"][i]),
      "ankle_x_m": float(x[i]),
      "sole_z_m": float(z[i]),
      "supported": bool(loaded[i]),
      "support_x_m": float(support_x[i]) if loaded[i] else None,
      "support_fz_N": float(fz[i]),
      "ankle_edge": nearest_edge(x[i], gaps),
    }

  def first(flag):
    hits = np.flatnonzero(flag)
    return sample(hits[0]) if hits.size else None

  # Preserve one-tick grazes for failure diagnosis, with explicit durations.
  transitions = np.flatnonzero(np.diff(loaded, prepend=False, append=False))
  landings = []
  for start, end in transitions.reshape(-1, 2):
    event = sample(start)
    event.update(
      initial_contact=bool(start == 0),
      support_ticks=int(end - start),
      support_time_s=float(end - start) / 500,
      peak_support_fz_N=float(fz[start:end].max()),
      contact_edge=nearest_edge(support_x[start], gaps),
    )
    landings.append(event)

  inside = np.flatnonzero(np.logical_or.reduce([(x > a) & (x < b) for a, b in gaps]))
  return {
    "landings": landings,
    "support_time_s": np.count_nonzero(loaded) / 500,
    "first_wall": first(wall),
    "wall_ticks": int(np.count_nonzero(wall)),
    "first_pit": first(pit),
    "lowest_over_gap": sample(inside[np.argmin(z[inside])]) if inside.size else None,
    "end": sample(-1),
  }


def diagnose_gap(data, gaps=DEFAULT_GAPS):
  """Summarize a native 500 Hz CSV or a structured array as JSON-ready values."""
  gaps = np.asarray(gaps, dtype=float)
  if (gaps.ndim != 2 or gaps.shape[1] != 2 or len(gaps) == 0 or
      not np.isfinite(gaps).all() or not (np.diff(gaps.ravel()) > 0).all()):
    raise ValueError("Expected non-overlapping gap intervals ordered by increasing x")
  if isinstance(data, (str, Path)):
    data = np.genfromtxt(data, names=True, delimiter=",", ndmin=1)
  required = {"t", "stop", "survived", "h_rel", "pelvis_tilt_deg", "torso_tilt_deg", *FAIL_FLAGS}
  required.update(f"{side}_{field}" for side in SIDES for field in FOOT_FIELDS)
  missing = required - set(data.dtype.names or ())
  if missing:
    raise ValueError(f"Missing telemetry fields: {sorted(missing)}")
  if not len(data) or not all(np.isfinite(data[k]).all() for k in required):
    raise ValueError("Empty or non-finite telemetry")
  if not np.allclose(data["t"], (np.arange(len(data)) + 1) / 500, rtol=0, atol=1e-8):
    raise ValueError("Expected consecutive 500 Hz samples starting at t=0.002 s")

  # Use the precise onboard flags even when rounded CSV angles/heights sit at
  # a threshold. Simultaneous criteria are recorded together.
  fall = np.logical_or.reduce([data[name].astype(bool) for name in FAIL_FLAGS])
  if not np.array_equal(fall, ~data["survived"].astype(bool)):
    raise ValueError("Fall flags disagree with survival status")
  failure = np.flatnonzero(fall | data["stop"].astype(bool))
  if failure.size:
    data = data[:failure[0] + 1]
  end = data[-1]
  reasons = [flag for flag in (*FAIL_FLAGS, "stop") if end[flag]]
  feet = {side: _foot(data, side, gaps) for side in SIDES}
  dropped = [s for s in SIDES if end[f"{s}_sole_z"] < -0.35] if end["fail_drop"] else []
  if end["fail_drop"] and not dropped:
    # A value infinitesimally below the threshold may print as exactly -0.35.
    dropped = [s for s in SIDES if end[f"{s}_sole_z"] == -0.35]
  return {
    "gaps_m": gaps.tolist(),
    "failure_reasons": reasons,
    "end_time_s": float(end["t"]),
    "end_h_rel_m": float(end["h_rel"]),
    "end_pelvis_tilt_deg": float(end["pelvis_tilt_deg"]),
    "end_torso_tilt_deg": float(end["torso_tilt_deg"]) if end["torso_tilt_deg"] >= 0 else None,
    "drop_feet": dropped,
    "pit_contact_feet": [s for s in SIDES if feet[s]["first_pit"] is not None],
    "wall_contact_feet": [s for s in SIDES if feet[s]["first_wall"] is not None],
    "feet": feet,
  }


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("csv", type=Path)
  ap.add_argument("--gap", type=float, nargs=2, action="append", metavar=("NEAR_X", "FAR_X"))
  args = ap.parse_args()
  print(json.dumps(diagnose_gap(args.csv, args.gap or DEFAULT_GAPS), indent=2, allow_nan=False))
