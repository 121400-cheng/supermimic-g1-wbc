"""Fit causal 20/40 ms pitch response forecasts on the archived G1 Step dataset.

Only regression courses fit coefficients. A leave-one-course-out check keeps all
actors and both legs of each course together. These are closed-loop SIL estimates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from tools.step_data import ACTORS, MATRIX, SUMMARY, check, select, sha

INDEX = "53f76e54f912425a39a8039b27e175c282f2a5e3e3587955b4a98dabbda34cd2"
JOINTS = [f"{side}_{joint}_pitch_joint" for side in ("left", "right") for joint in ("hip", "ankle")]
PROFILES = ("clean", "combined")
FEATURES = ["1", "y[t]", "0.020*v[t]", "y[t]-y[t-1]", "u[t-2]-y[t]-tau_s*v[t]",
            "u[t-1]-u[t-2]", "u[t]-u[t-1]"]
CAP_RAD = .020


def metadata(src, models):
    import onnx

    reference = None
    for actor in ACTORS:
        info = models[actor]
        path = src/info["relative_path"]
        check(path, info["sha256"])
        model = onnx.load_model(path, load_external_data=False)
        props = {p.key: p.value for p in model.metadata_props}
        keys = ("joint_names", "action_scale", "joint_stiffness", "joint_damping")
        config = {key: props[key] for key in keys}
        if reference is not None and reference != config:
            raise ValueError("Different ONNX control metadata")
        reference = config
    names = [s.strip() for s in config["joint_names"].split(",")]
    indices = [names.index(name) for name in JOINTS]
    if len(set(names)) != 29 or indices != [0, 4, 6, 10]:
        raise ValueError("Pitch joint order differs from deployment")
    values = np.array([config[k].split(",") for k in keys[1:]], dtype=np.float64)
    if values.shape != (3, 29) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid control scales or PD coefficients")
    scale, kp, kd = values[:, indices]
    if not np.allclose(kd/kp, kd[0]/kp[0], rtol=1e-10, atol=0):
        raise ValueError("Pitch axes need a common Kd/Kp for the deployed feature")
    return dict(joints=JOINTS, indices=indices, scale=scale.tolist(), kp=kp.tolist(), kd=kd.tolist(),
                tau_s=float(kd[0]/kp[0]))


def samples(obs, action, tick, valid, control):
    """Rows are decisions, then legs, then [differential pitch, hip, ankle].

    The seven inputs use time t or earlier. The last three columns are labels.
    Slice targets within each episode before applying the archived validity mask.
    """
    n = len(obs)
    if (n < 3 or obs.shape != (n, 997) or action.shape != (n, 29) or valid.shape != (n,)
            or valid.dtype != np.bool_ or not np.array_equal(tick, 10*np.arange(1, n+1))
            or not np.isfinite(obs).all() or not np.isfinite(action).all()):
        raise ValueError("Invalid recording, joint tensors or clock")
    history = obs[:, 60:930].reshape(n, 3, 10, 29)
    if (not np.array_equal(history[1:, :, :-1], history[:-1, :, 1:])
            or not np.array_equal(history[1:, 2, -1], action[:-1])):
        raise ValueError("History shift or previous action mismatch")

    def channels(values, scale=1.):
        hip, ankle = np.moveaxis((values[:, control["indices"]].astype(float)*scale).reshape(n, 2, 2), 2, 0)
        return np.stack(((ankle-hip)/2, hip, ankle), axis=-1)

    y, prev = channels(history[:, 0, -1]), channels(history[:, 0, -2])
    v = channels(history[:, 1, -1])
    older = channels(history[:, 2, -2], control["scale"])
    last = channels(history[:, 2, -1], control["scale"])
    du = channels(action, control["scale"]) - last
    x = np.stack((np.ones_like(y), y, .020*v, y-prev, older-y-control["tau_s"]*v, last-older, du), axis=-1)
    labels = np.stack((y[1:-1]-y[:-2], y[2:]-y[:-2], du[1:-1]), axis=-1)
    return np.concatenate((x[:-2], labels), axis=-1)[valid[:-2]]


def load(data, src):
    check(data/"index.json", INDEX)
    check(src/"summary.json", SUMMARY)
    check(src/"matrix.json", MATRIX)
    previous = json.loads((src/"summary.json").read_bytes())
    index = json.loads((data/"index.json").read_bytes())
    if not (index["complete"] and index["matrix_sha256"] == MATRIX and index["summary_sha256"] == SUMMARY
            and index["policy_hz"] == 50 and index["physics_hz"] == 500 and len(index["episodes"]) == 208):
        raise ValueError("Expected 208 audited Step recordings")
    control = metadata(src, previous["models"])
    expected = {(r["actor"], r["case"]): r for r in select(previous["episodes"])}
    groups = defaultdict(list)
    for row in index["episodes"]:
        actor = row["actor"]
        old = expected.pop((actor, row["case"]), None)
        if (old is None or row["onnx_sha256"] != previous["models"][actor]["sha256"]
                or any(row[k] != old[k] for k in ("split", "profile", "course", "csv_sha256", "servo_sha256"))):
            raise ValueError("Episode membership, split or source mismatch")
        file = data/row["file"]
        check(file, row["sha256"])
        with np.load(file, allow_pickle=False) as d:
            block = samples(d["obs"], d["raw_action"], d["tick"], d["valid"], control)
        groups[row["profile"], row["split"]].append((row["course"], block))
    if expected:
        raise ValueError("Missing episodes")
    return control, groups


def fit(rows):
    """Direct forecasts at both horizons. Never feed the next command into the state predictor."""
    beta, _, rank, _ = np.linalg.lstsq(rows[:, :7], rows[:, 7:9], rcond=None)
    if rank != 7 or not np.isfinite(beta).all():
        raise ValueError("Unidentifiable regression")
    du = rows[:, 6]
    slope = float((du @ rows[:, 9]) / (du @ du))
    return beta, slope, float(np.clip(slope, 0., .5))


def evaluate(rows, prediction, advance):
    def rms(error):
        return float(np.sqrt(np.mean(error**2))*1000)

    result = dict(n=len(rows))
    for h in (1, 2):
        observed = rows[:, 6+h]
        result[f"q_{20*h}ms_rmse_mrad"] = dict(hold=rms(observed), velocity=rms(observed-h*rows[:, 2]),
                                              arx=rms(observed-prediction[:, h-1]))
    result["next_command_rmse_mrad"] = dict(hold=rms(rows[:, 9]), lead=rms(rows[:, 9]-advance),
                                            capped_lead=rms(rows[:, 9]-advance.clip(-CAP_RAD, CAP_RAD)))
    return result


def cross_validate(train):
    """Leave out a whole course including its seeds, actors and both legs."""
    course = np.concatenate([np.full(len(a)*2, c) for c, a in train])
    rows = np.concatenate([a[:, :, 0].reshape(-1, 10) for _, a in train])
    predicted = np.empty_like(rows[:, 7:9])
    advance = np.empty(len(rows))
    folds = {}
    for key in np.unique(course):
        test = course == key
        beta, slope, alpha = fit(rows[~test])
        predicted[test] = rows[test, :7] @ beta
        advance[test] = alpha * rows[test, 6]
        folds[str(key)] = dict(n=int(test.sum()), slope=slope, alpha=alpha,
                               du_gain_20ms=float(beta[6, 0]), du_gain_40ms=float(beta[6, 1]))
    return dict(folds=folds, **evaluate(rows, predicted, advance))


def profile(train, test):
    if {c for c, _ in train} & {c for c, _ in test}:
        raise ValueError("Course leakage")
    regression, holdout = [np.concatenate([a for _, a in group]) for group in (train, test)]
    rows, unseen = [a[:, :, 0].reshape(-1, 10) for a in (regression, holdout)]
    cv = cross_validate(train)
    beta, slope, alpha = fit(rows)

    def metrics(a, coeff=beta):
        return evaluate(a, a[:, :7] @ coeff, alpha*a[:, 6])

    legs = {}
    for side, name in enumerate(("left", "right")):
        legs[name] = {}
        for axis, channel in enumerate(("differential", "hip", "ankle")):
            training, validation = regression[:, side, axis], holdout[:, side, axis]
            coeff = beta if not axis else fit(training)[0]
            legs[name][channel] = dict(beta_20ms=coeff[:, 0].tolist(), beta_40ms=coeff[:, 1].tolist(),
                                       holdout=metrics(validation, coeff))
    direction = {}
    for name, sign in (("positive", 1), ("negative", -1)):
        subset = rows[sign*rows[:, 6] > 0]
        direction[name] = dict(slope=fit(subset)[1], holdout=metrics(unseen[sign*unseen[:, 6] > 0]))
    return dict(episodes=dict(regression=len(train), holdout=len(test)),
                beta_20ms=beta[:, 0].tolist(), beta_40ms=beta[:, 1].tolist(),
                du_gain_20ms=float(beta[6, 0]), du_gain_40ms=float(beta[6, 1]),
                prior_command_pulse_gain_20ms=float(beta[5, 0]-beta[6, 0]),
                slope=slope, alpha=alpha, regression=metrics(rows), cross_validation=cv,
                holdout=metrics(unseen), by_direction=direction, by_leg=legs)


def run(data, src, out):
    control, groups = load(data, src)
    profiles = {k: profile(groups[k, "regression"], groups[k, "holdout"]) for k in PROFILES}
    result = dict(
        schema=1, alpha=profiles["combined"]["alpha"], tau_s=control["tau_s"], control=control,
        source=dict(index_sha256=INDEX, old_summary_sha256=SUMMARY, old_matrix_sha256=MATRIX,
                    script_sha256=sha(Path(__file__)), episodes=208, policy_hz=50),
        scope="Archived closed-loop SIL. Coefficients include sensor lag, control feedback, contacts and "
              "the logged policy. The conditional gains do not identify a physical actuator transfer function.",
        channel="y=(ankle_pitch-hip_pitch)/2 relative to default. v is its velocity. u is the same "
                "projection of raw_action*action_scale. Positive and negative refer to the sign of du.",
        features=FEATURES, forecast="y[t+h] = y[t] + dot(beta_h, features). tau_s=Kd/Kp, not a delay. "
                                   "The two horizons use separate direct forecasts. Hip and ankle diagnostics "
                                   "fit their own rows. The differential fit pools legs.",
        selection="Fit only on archived regression courses. Use t with an archived valid label and two "
                  "following records. Holdout stays separate. Combined includes stairs and flat as well as "
                  "gaps. Clean includes gaps only. No profile contrast isolates a single causal effect.",
        lead="Clip sum(du[t]*du[t+1])/sum(du[t]^2) to [0,0.5] using combined regression. "
             "Next-command prediction only. Capped diagnostic clips the advance at 20 mrad without "
             "the deployed direction, contact or reach gates.",
        lag="du_gain is the partial coefficient on the current 20 ms increment at each horizon. "
            "For a previous-command pulse with u[t] fixed, the 20 ms coefficient is beta[5]-beta[6].",
        profiles=profiles)
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/g1_step/data"))
    parser.add_argument("--src", type=Path, default=Path("runs/g1_stride/eval"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-lead/servo.json"))
    args = parser.parse_args()
    report = run(args.data, args.src, args.out)
    for key, values in report["profiles"].items():
        print(key, values["alpha"], values["beta_40ms"], values["holdout"])
