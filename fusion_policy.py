"""Reference reconstruction of the G1 50 Hz edge-history frontend.

The first 997 values of the policy packet are the original Step observations.
The last two are near/far forward distances in metres, or (-9, -9) to bypass.
"""
from __future__ import annotations

import numpy as np

CONTRACT = "step-edge-v1"
PITCH = np.float32(.175)
UNAVAILABLE = np.float32(-9.0)
MAX_AGE_US = 60_000
MAX_GAP_US = 40_000
WINDOW_US = 80_000
SAMPLES = 5


def measure(scan):
    """Reconstruct the quantised lips independently from the median scan stripe."""
    scan = np.asarray(scan, dtype=np.float32)
    if scan.ndim != 2 or scan.shape[1] != 63:
        raise ValueError("Expected 63 heights per decision")
    band = scan.reshape(-1, 7, 9)[:, 1:6]
    stripe = np.median(band, axis=1)
    low = stripe < np.float32(-.38)
    n = low.sum(axis=1)
    first, last = low.argmax(1), 8 - low[:, ::-1].argmax(1)
    exit_support = stripe[np.arange(len(scan)), np.minimum(8, last + 1)] > np.float32(-.18)
    valid = ((n >= 1) & (n <= 3) & (last - first + 1 == n) & (last < 8) & exit_support
             & np.isfinite(band).all(axis=(1, 2)))
    raw = np.stack((first - .5, last + .5), axis=1).astype(np.float32)*PITCH - np.float32(.30)
    raw[~valid] = UNAVAILABLE
    return raw


def filter_history(scan, vx, now_us, stamp_us):
    """Single episode, past and present only. No world position or actual velocity is an input."""
    raw = measure(scan)
    vx = np.asarray(vx, dtype=np.float32)
    now_us, stamp_us = np.asarray(now_us), np.asarray(stamp_us)
    if any(x.shape != (len(raw),) for x in (vx, now_us, stamp_us)):
        raise ValueError("Inconsistent command or timestamp counts")
    if any(x.dtype.kind not in "iu" for x in (now_us, stamp_us)):
        raise ValueError("Timestamps must be integer microseconds")
    output = np.full_like(raw, UNAVAILABLE)
    history = []
    for i, (pair, v, now, stamp) in enumerate(zip(raw, vx, now_us, stamp_us, strict=True)):
        now, stamp = int(now), int(stamp)
        if (stamp < 0 or not 0 <= now - stamp <= MAX_AGE_US or pair[0] == UNAVAILABLE
                or not np.float32(.34) < v < np.float32(1.18)
                or (history and (now <= int(now_us[i-1]) or stamp < history[-1][0]))):
            history.clear()
            continue
        if history and (now - int(now_us[i-1]) > MAX_GAP_US or stamp - history[-1][0] > MAX_GAP_US):
            history.clear()
        if history and stamp == history[-1][0]:
            if not np.array_equal(history[-1][2], pair):
                history.clear()
                continue
        else:
            history.append((stamp, float(v), pair))
            history = history[-SAMPLES:]
        for side in range(2):
            estimates = []
            t = now
            distance = 0.
            for ts, speed, sample in reversed(history):
                if now-ts > WINDOW_US:
                    break
                distance += (t-ts)*1e-6*speed
                t = ts
                value = float(sample[side])-distance
                if estimates and (abs(value-estimates[0]) > 1.5*float(PITCH)
                                  or (side == 0 and sample[0] <= np.float32(-.30))):
                    break
                estimates.append(value)
                if side == 0 and sample[0] <= np.float32(-.30):
                    break
            output[i, side] = sum(estimates)/len(estimates)
        if output[i, 0] >= output[i, 1]:
            output[i] = UNAVAILABLE
            history.clear()
    return output


def corrections(phase, obs, edges, lift_gain, reach_gain):
    """Independent NumPy oracle for the frozen Step equations with external lip positions."""
    if (phase.shape != (len(obs), 2, 6) or obs.shape != (len(obs), 997)
            or edges.shape != (len(obs), 2)):
        raise ValueError("Invalid Step tensor layout")
    x, _, xf, zf, p, pf = np.moveaxis(phase, -1, 0)
    near, far = edges[:, :1], edges[:, 1:]
    raw = measure(obs[:, 934:])
    cmd = obs[:, 930:934]
    eligible = ((raw[:, 0] != UNAVAILABLE) & (edges[:, 0] < edges[:, 1])
                & (np.abs(raw-edges) <= .35).all(1)
                & (cmd[:, 0] > .34) & (cmd[:, 0] < 1.18)
                & (abs(cmd[:, 1]) < .25) & (cmd[:, 3] > .64))

    def unit(v):
        return v.clip(0., 1.)

    approach = unit((xf-near+.12)/.15) * unit((far+.08-x)/.13)
    active = eligible[:, None] * unit((.40-p)/.30) * unit((xf-x-.025)/.085) * approach
    lift = lift_gain * active * unit((far+.10-xf)/.12) * unit((.10-zf)/.085) * (1.-.65*pf)
    commit = (x >= near) | (xf >= (near+far)*.5)
    goal = np.where(commit, np.maximum(xf, far+.060), np.minimum(xf, near-.070))
    contact = unit((pf-.08)/.48)
    reach = reach_gain*active*np.where(commit, .55+.45*contact, contact)*((goal-xf)/.10).clip(-1., 1.)
    delta = np.zeros((len(obs), 29), np.float32)
    delta[:, [0, 6]] = -.5*lift-reach
    delta[:, [3, 9]] = lift
    delta[:, [4, 10]] = -.5*lift+reach
    return dict(lift=lift, reach=reach, goal=goal, delta=delta, enabled=eligible)
