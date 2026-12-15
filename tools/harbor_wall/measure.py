"""Post-exit observations only. Slide no measurements into the controller."""

import numpy as np
from tools import arc_edge as edge
from tools.bridge_review import require

SIDES = ("left", "right")


def phase(d, i):
    # The seven-sample load rule matches the parent study. It is independent
    # of the pre-step command phase and may precede/follow its transition.
    feet = []
    loads = []
    for name in SIDES:
        f = d[name + "_support_fz"][max(i - 6, 0) : i + 1]
        loads.append(float(f[-1]))
        if f[-1] > 60 and np.count_nonzero(f > 60) >= 5:
            feet.append(name)
    stage = int(d["stage"][i])
    return dict(
        tick=i,
        ms=2 * (i + 1),
        stage=stage,
        swing=SIDES[int(d["leg"][i])] if stage else None,
        elapsed_ms=int(round(d["elapsed"][i])) if stage else None,
        loaded=feet,
        fz_n=loads,
    )


def arrivals(d):
    packet = d["packet"].astype(int)
    require(
        np.array_equal(packet, d["packet_seq"])
        and np.all((packet >= 0) & (packet <= d["tick"] + 1)),
        "Packet clock",
    )
    live = (packet > 0) & (d["applied_seq"] > 0) & (d["stop"] == 0)
    hit = np.flatnonzero(live & (d["hApplied"][np.maximum(packet - 1, 0)] > 0))
    # Tick i is the write BEFORE integrating row i, including held packets.
    return [[int(i), int(packet[i]) - 1] for i in hit]


def first_wall(d):
    flags = np.column_stack([d[k + "_wall"] > 0 for k in SIDES])
    hits = np.flatnonzero(flags.any(axis=1))
    if not len(hits):
        return None
    i = int(hits[0])
    require(flags[i].sum() == 1, "Simultaneous bilateral onset")
    return i, int(flags[i, 1])


def contact(model, state, ids, pose, d):
    first = first_wall(d)
    if first is None:
        return None
    i, side = first
    hits = edge.candidates(model, state, ids[side], pose[i + 1])
    require(
        len({(v["deck"], v["sign"]) for v in hits}) == 1,
        "Unknown or ambiguous wall face",
    )
    v = hits[0]
    return dict(tick=i, side=side, deck=v["deck"], sign=v["sign"], candidates=hits)


def window(model, state, ids, pose, d, mark):
    i = mark["tick"]
    if i >= len(d["tick"]):
        return None
    require(i > 0, "No pre-contact pose")
    foot = ids[mark["side"]]
    samples = []
    for j in range(max(0, i - 5), min(i + 6, len(d["tick"]))):
        geo = edge.clearance(model, state, foot, pose[j + 1], mark)
        samples.append(
            dict(**phase(d, j), **geo, wall=bool(d[SIDES[mark["side"]] + "_wall"][j]))
        )
    return dict(
        side=SIDES[mark["side"]],
        deck=mark["deck"],
        sign=mark["sign"],
        ms=2 * (i + 1),
        samples=samples,
    )


def frame(window, offset=0):
    return next(s for s in window["samples"] if s["ms"] == window["ms"] + offset)


def first_change(a, b):
    n = min(len(a), len(b))
    changed = np.flatnonzero((a[:n] != b[:n]).any(axis=1))
    return int(changed[0]) * 2 if len(changed) else None
