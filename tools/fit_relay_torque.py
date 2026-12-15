"""Estimate one-policy-period PD uncertainty on historical Step logs only."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from relay_torque import LIMITS, PITCH, TorqueGuard
from tools.eval_fusion import CONTROL_SHA
from tools.lead_servo import INDEX
from tools.step_data import check, sha
from tools.train_step import write_json

DATA = Path("runs/g1_step/data")
SOURCE = Path("runs/g1_stride/eval")
PROFILES = ("clean", "combined")


def control():
    path = SOURCE/"default_s1/meta.txt"
    check(path, CONTROL_SHA)
    meta = dict(line.split("=") for line in path.read_text().splitlines())
    names = [meta["joint_names"].split(",")[k] for k in PITCH]
    expected = [side+"_"+joint+"_joint" for side in ("left", "right")
                for joint in ("hip_pitch", "knee", "ankle_pitch")]
    if names != expected:
        raise ValueError("Wrong pitch joint order")
    scale, kp, kd = (np.array(meta[k].split(","), float)[list(PITCH)]
                     for k in ("action_scale", "joint_stiffness", "joint_damping"))
    # Cross-check the historical MuJoCo actuator_forcerange against the deployed scaling convention.
    np.testing.assert_allclose(4*kp*scale, LIMITS, atol=1.e-5, rtol=0.)
    return dict(schema=1, names=names, indices=list(PITCH), scale=scale.tolist(), kp=kp.tolist(),
                kd=kd.tolist(), limit_nm=list(LIMITS), lag_s=.020, brake_s=.004, play_rad=.002)


def samples(obs, action, tick, cfg):
    n = len(obs)
    if (n < 2 or obs.shape != (n, 997) or action.shape != (n, 29)
            or not np.array_equal(tick, 10*np.arange(1, n+1))
            or not np.array_equal(obs[1:, 901:930], action[:-1])
            or not np.isfinite(obs).all() or not np.isfinite(action).all()):
        raise ValueError("Invalid history or command alignment")
    q, v = (obs[:, start:start+29][:, PITCH].astype(float) for start in (321, 611))
    target = action[:-1, PITCH] * cfg["scale"]
    kp, kd = np.asarray(cfg["kp"]), np.asarray(cfg["kd"])
    now = kp*(target-q[:-1])-kd*v[:-1]
    forecast = now-kp*cfg["lag_s"]*v[:-1]
    measured = kp*(target-q[1:])-kd*v[1:]
    reserve = kp*(cfg["play_rad"]+cfg["brake_s"]*abs(v[:-1]))
    return np.stack((now, forecast, measured, reserve), axis=1)


def metrics(batch, cfg):
    now, forecast, observed, reserve = np.moveaxis(batch, 1, 0)
    error = abs(observed-forecast)
    bound = np.maximum(abs(now), abs(forecast)) + reserve + cfg["error_nm"]
    flagged = bound > cfg["limit_nm"]
    high = abs(observed) > cfg["limit_nm"]
    return dict(frames=len(batch), joint_samples=int(high.size),
                now_mae_nm=float(abs(now-observed).mean()), forecast_mae_nm=float(error.mean()),
                upper_bound_coverage=float((abs(observed) <= bound).mean()),
                reserved_over_limit=int(flagged.sum()), proxy_over_limit=int(high.sum()),
                missed_over_limit=int((~flagged & high).sum()), false_alarms=int((flagged & ~high).sum()))


def fit(data=DATA):
    check(data/"index.json", INDEX)
    cfg = control()
    groups = defaultdict(list)
    courses = {}
    for row in json.loads((data/"index.json").read_bytes())["episodes"]:
        if row["actor"] not in ("default_s1", "default_s2") or row["scene"] != "gap":
            continue
        course, split, profile = row["course"], row["split"], row["profile"]
        if courses.setdefault(course, split) != split or profile not in PROFILES:
            raise ValueError("Course leakage or unknown link")
        path = data/row["file"]
        check(path, row["sha256"])
        with np.load(path, allow_pickle=False) as d:
            groups[course, profile].append(samples(d["obs"], d["raw_action"], d["tick"], cfg))
    if len(courses) != 12 or len(groups) != 24 or any(len(v) != 2 for v in groups.values()):
        raise ValueError("Expected two historical seeds on each course and link")
    blocks = {k: np.concatenate(v) for k, v in groups.items()}
    pooled = {(s, p): np.concatenate([x for (c, k), x in blocks.items() if courses[c] == s and k == p])
              for s in ("regression", "holdout") for p in PROFILES}
    # Separate calibration by profile, then keep the larger per-joint reserve without an online profile flag.
    errors = {}
    for p in PROFILES:
        x = pooled["regression", p]
        errors[p] = np.quantile(abs(x[:, 2]-x[:, 1]), .95, axis=0, method="higher").tolist()
    cfg["error_nm"] = np.maximum(*errors.values()).tolist()
    TorqueGuard(cfg)
    cfg.update(index_sha256=INDEX, meta_sha256=CONTROL_SHA, script_sha256=sha(Path(__file__)),
               guard_sha256=sha(Path("relay_torque.py")), per_profile_q95_nm=errors,
               limit_source="runs/g1_stride/eval/flat.mjb symmetric actuator force ranges, checked against 4 Kp scale",
               scope="Offline Step SIL, 48 default gap episodes. Fit on eight regression courses only. "
                     "Four different courses for validation. No Relay trajectories or measured motor torque.",
               target="Hold the current command and recompute pre-clip PD demand with the next observed "
                      "q and dq at +20 ms. This proxy excludes changing references and unobserved intersample peaks.",
               guard="Test constant-velocity PD at 0 and 20 ms. Reserve Kp times 2 mrad play plus 4 ms "
                     "velocity travel during braking and worst-profile per-axis 95th percentile absolute "
                     "forecast error. A request above the reduced budget may not increase at either endpoint. "
                     "Coverage is empirical and does not guarantee a physical torque limit.",
               summary={f"{s}_{p}": metrics(x, cfg) for (s, p), x in pooled.items()},
               courses={c: dict(split=s, **{p: metrics(blocks[c, p], cfg) for p in PROFILES})
                        for c, s in sorted(courses.items())})
    return cfg


if __name__ == "__main__":
    report = fit()
    write_json(Path("review/g1-relay/torque.json"), report)
    print(report["error_nm"], report["summary"])
