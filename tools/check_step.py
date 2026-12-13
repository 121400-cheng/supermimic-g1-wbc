"""CPU audit of the 64 STEP holdouts. Evaluate each policy on its own recorded history."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from tools.step_data import check, check_actions, pack, sha

MATRIX = "6437ac1f935ae3c6e70f2054273324c94a4837373f7122a8d284adf7a2e75396"
NAMES = tuple(f"{arm}_s{i}" for arm in ("lift", "step") for i in (1, 2))
EPS = 1e-6


def phase_labels(d, phase):
    """Match pre-decision predictions to post-step telemetry. Never pad a terminal state."""
    n = len(d)
    if (not n or phase.shape != ((n+9)//10, 2, 6) or not np.isfinite(phase).all()
            or not all(np.isfinite(d[k]).all() for k in d.dtype.names)
            or not np.allclose(d["t"], (np.arange(n)+1)/500, atol=1e-8, rtol=0)
            or np.any((phase[..., 4:] < 0) | (phase[..., 4:] > 1))):
        raise ValueError("Invalid phase predictions, telemetry or 500 Hz clock")
    # Keep t=0 for the unpaired forecast. There is no CSV state preceding that decision.
    tick = np.arange(0, n, 10)
    tick = tick[tick+49 < n]
    canonical = tick > 0
    now, future = (tick-1).clip(min=0), tick+49
    healthy = ((d["stop"] == 0) & (d["survived"] == 1) & (d["fail_drop"] == 0)
               & (d["z_stance"] >= -.35) & (d["torso_tilt_deg"] <= 25)
               & (d["pelvis_tilt_deg"] <= 25))
    # Independent inclusive check of every tick in the 100 ms training-label window.
    valid = canonical.copy()
    valid[canonical] = healthy[now[canonical, None]+np.arange(51)].all(axis=1)

    def feet(field, idx):
        return np.column_stack([d[f"{side}_{field}"][idx] for side in ("left", "right")])

    pelvis = d["x"][now, None]
    def loaded(idx):
        return feet("support_fz", idx).astype(np.float32) >= 20

    return dict(canonical=canonical, valid=valid, phase=phase[tick//10],
                load=loaded(now), future=loaded(future),
                x=feet("ankle_x", now)-pelvis, xf=feet("ankle_x", future)-pelvis,
                z=feet("sole_z", now), zf=feet("sole_z", future))


def classification(probability, truth):
    predicted = probability >= .5
    tp = int(np.sum(predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    positives = int(truth.sum())
    negatives = truth.size-positives
    return dict(feet=truth.size, loaded=positives, tp=tp, tn=tn,
                accuracy=(tp+tn)/truth.size if truth.size else None,
                balanced_accuracy=(tp/positives+tn/negatives)/2 if positives and negatives else None,
                brier=float(np.mean((probability.astype(float)-truth)**2)) if truth.size else None)


def phase_summary(data, report_z):
    """Pool foot samples, keeping the persistence comparison on identical windows."""
    y = {k: np.concatenate([x[k] for x in data]) for k in data[0]}
    result = dict(all_future=classification(y["phase"][..., 5], y["future"]))
    for key in ("canonical", "valid"):
        mask = y[key]
        p, now, future = y["phase"][mask], y["load"][mask], y["future"][mask]
        changed = now != future
        group = dict(frames=len(p), current=classification(p[..., 4], now),
                     future=classification(p[..., 5], future), hold=classification(now, future),
                     future_on_changes=classification(p[..., 5][changed], future[changed]))
        for i, axis in enumerate(("x", "z", "xf", "zf")):
            if report_z or not axis.startswith("z"):
                group[axis+"_mae_m"] = float(np.abs(p[..., i]-y[axis][mask]).mean()) if len(p) else None
        for axis in ("x", "z") if report_z else ("x",):
            drift = y[axis][mask]-y[axis+"f"][mask]
            group["hold_"+axis+"_mae_m"] = float(np.abs(drift).mean()) if len(p) else None
        result[key] = group
    return result


def actions(diag, recorded, q_des, default, scale, *, lift_only=False):
    """Check raw and scaled outputs, correction support, and activation independently."""
    n = len(recorded)
    shapes = {"action": (n, 29), "base": (n, 29), "delta_rad": (n, 29),
              "phase": (n, 2, 6), "target_x": (n, 2), "lift_rad": (n, 2), "reach_rad": (n, 2)}
    if (not n or any(diag[k].shape != shape for k, shape in shapes.items())
            or recorded.shape != (n, 29) or q_des.shape != recorded.shape
            or default.shape != (29,) or scale.shape != (29,) or not (scale > 0).all()
            or not all(np.isfinite(x).all() for x in (recorded, q_des, default, scale, *diag.values()))):
        raise ValueError("Invalid decision tensors")
    raw, delta = diag["action"], diag["delta_rad"]
    lift, reach = diag["lift_rad"], diag["reach_rad"]
    expected = np.zeros_like(delta)
    expected[:, [0, 6]] = -.5*lift-reach
    expected[:, [3, 9]] = lift
    expected[:, [4, 10]] = -.5*lift+reach
    errors = dict(max_actor_error=float(np.abs(raw-recorded).max()),
                  max_target_error_rad=float(np.abs(default+raw*scale-q_des).max()),
                  max_composition_error_rad=float(np.abs((raw-diag["base"])*scale-delta).max()),
                  max_structure_error_rad=float(np.abs(expected-delta).max()))
    if max(errors.values()) > 1e-4:
        raise ValueError(f"Action mismatch: {errors}")
    if np.abs(delta).max() > .14+EPS or np.any(np.abs(delta-expected) > EPS):
        raise ValueError("Out-of-bound or unexpected joint correction")
    reach_on = np.abs(reach) > EPS
    target_on = diag["target_x"] != 0
    if (target_on != reach_on).any() or (lift_only and reach_on.any()):
        raise ValueError("Unexpected landing target or reach")
    result = dict(frames=n, max_delta_rad=float(np.abs(delta).max()),
                  max_step_rad=float(np.abs(np.diff(recorded, axis=0)*scale).max(initial=0)), **errors)
    for label, fired in (("lift", np.abs(lift) > EPS), ("reach", reach_on), ("target", target_on),
                         ("active", (np.abs(delta[:, :12]) > EPS).reshape(n, 2, 6).any(2))):
        result[label+"_frames"] = int(fired.any(1).sum())
        result[label+"_feet"] = int(fired.sum())
    return result


def scan_gate(obs):
    """Check the median scan stripe independently using depressed-cell counts and span."""
    center = np.median(obs[:, 934:].reshape(-1, 7, 9)[:, 1:6], axis=1)
    low = center < -.38
    count = low.sum(1)
    first, last = low.argmax(1), 8-low[:, ::-1].argmax(1)
    deck = (last < 8) & (center[np.arange(len(center)), (last+1).clip(max=8)] > -.18)
    vx, vy, _, h = obs[:, 930:934].T
    return ((count >= 1) & (count <= 3) & (last-first+1 == count) & deck
            & (vx > .34) & (vx < 1.18) & (np.abs(vy) < .25) & (h > .64))


def summarize(records):
    rows, labels = zip(*records, strict=True)
    out = dict(episodes=len(rows))
    for key in rows[0]:
        if key.startswith("max_"):
            out[key] = max(r[key] for r in rows)
        elif key.endswith(("_frames", "_feet")) or key in ("ticks", "frames"):
            out[key] = sum(r[key] for r in rows)
    for field in ("frames", "gate_frames", "active_frames", "lift_frames", "reach_frames", "target_frames"):
        out["nongap_"+field] = sum(r.get(field, 0) for r in rows if r["scene"] != "gap")
    out["phase"] = phase_summary(labels, report_z=all(r["scene"] != "stairs" for r in rows))
    return out


def save_predictions(root, row, scan, diag):
    """Retain full prediction streams, including t=0 and right-censored decisions."""
    if row["scene"] != "gap":
        return None
    path = root/"predictions"/row["actor"]/(row["case"]+".npz")
    values = dict(scan=scan, **{k: diag[k] for k in ("phase", "target_x", "lift_rad", "reach_rad")})
    n = (row["ticks"]+9)//10
    for key, value in values.items():
        expected = {"scan": (n, 63), "phase": (n, 2, 6)}.get(key, (n, 2))
        if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid prediction stream: {key}")
    if not path.exists():
        buffer = BytesIO()
        np.savez_compressed(buffer, **values)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(buffer.getbuffer())
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(values) or any(
            saved[k].dtype != v.dtype or not np.array_equal(saved[k], v) for k, v in values.items()
        ):
            raise ValueError(f"Saved predictions differ: {path}")
    return sha(path)


def audit_episode(root, row, replay, policy, session, baseline):
    import torch
    from tools.foothold_phase import read_csv
    from tools.verify_actor_traces import _history

    frames, default, scale, digest = replay
    decisions = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), decisions["cmd"], decisions["scan"])
    if not np.isfinite(obs).all():
        raise ValueError("Nonfinite reconstructed observation")
    with torch.inference_mode():
        x = torch.from_numpy(obs)
        diag = {k: v.numpy() for k, v in policy.diagnose(x).items()}
        np.testing.assert_allclose(policy(x).numpy(), diag["action"], rtol=0, atol=EPS)
    raw = decisions["raw_action"]
    metrics = actions(diag, raw, decisions["q_des"], default, scale,
                      lift_only=row["actor"].startswith("lift_"))
    gate = scan_gate(obs)
    metrics["gate_frames"] = int(gate.sum())
    if np.any(np.abs(diag["delta_rad"][~gate]) > EPS):
        raise ValueError("Correction outside the predicted scan/command gate")
    metrics["max_onnx_error"] = check_actions(session, obs, raw)
    # Replay the unmodified ONNX on this actor's history, not the baseline's own trajectory.
    key = baseline.get_inputs()[0].name
    reference = np.concatenate([baseline.run(None, {key: x[None]})[0] for x in obs])
    if reference.shape != raw.shape or not np.isfinite(reference).all():
        raise ValueError("Invalid same-history baseline inference")
    deployed = decisions["q_des"]-(default+reference*scale)
    metrics["max_base_error"] = float(np.abs(reference-diag["base"]).max())
    metrics["max_deployed_delta_rad"] = float(np.abs(deployed).max())
    metrics["max_deployed_delta_error_rad"] = float(np.abs(deployed-diag["delta_rad"]).max())
    if (metrics["max_base_error"] > 1e-4 or metrics["max_deployed_delta_error_rad"] > 1e-4
            or metrics["max_deployed_delta_rad"] > .14+1e-4):
        raise ValueError("Same-history baseline output or target correction mismatch")
    path = root/"eval"/row["csv"]
    check(path, row["csv_sha256"])
    check(root/"eval"/row["servo_file"], row["servo_sha256"])
    telemetry = read_csv(path)
    if len(telemetry) != len(frames):
        raise ValueError("CSV does not match trace length")
    labels = phase_labels(telemetry, diag["phase"])
    count = len(labels["future"])
    # The diagnostic labels never enter the policy. Count activations on loaded feet as
    # a separate check of whether the forecast is reliable on the frames being acted on.
    for key in ("lift", "reach"):
        fired = np.abs(diag[key+"_rad"][:count]) > EPS
        for mask in ("canonical", "valid"):
            selected = fired & labels[mask][:, None]
            metrics[mask+"_"+key+"_feet"] = int(selected.sum())
            metrics[mask+"_"+key+"_loaded_feet"] = int((selected & labels["load"]).sum())
    info = {k: row[k] for k in ("actor", "case", "scene", "profile", "ticks", "passed", "fall",
                                 "csv_sha256", "servo_sha256")}
    predictions_sha = save_predictions(root, row, decisions["scan"], diag)
    return dict(**info, trace_sha256=digest, predictions_sha256=predictions_sha,
                **metrics, future_frames=count,
                censored_frames=len(raw)-count, canonical_frames=int(labels["canonical"].sum()),
                valid_frames=int(labels["valid"].sum())), labels


def run(root, build, checkpoints, jobs):
    import torch
    from cpp_deploy.verify_replay import CONFIG_KEYS, model_config
    from tools import eval_step as ev
    from tools.check_stride import capture
    from tools.export_step import load_policy, session

    torch.set_num_threads(1)
    folder = root/"eval"
    check(folder/"matrix.json", MATRIX)
    frozen = json.loads((folder/"matrix.json").read_bytes())
    cases = ev.matrix()
    summary = folder/"summary.json"
    digest = sha(summary)
    report = json.loads(summary.read_bytes())
    models, rows = report["models"], report["episodes"]
    if (not report["complete"] or report["matrix_sha256"] != MATRIX or set(models) != ev.ACTORS
            or frozen["protocol"]["cases"] != cases
            or len({m["meta_sha256"] for m in models.values()}) != 1):
        raise ValueError("Incomplete or changed STEP evidence")
    ev.stride.old.audit.check_order(rows, set(models), cases)
    for k, h in ev.stride.old.PINNED.items():
        check(build/k, h)
    holdout = {c["case"]: c for c in cases if c["split"] == "holdout"}
    if len(holdout) != 16:
        raise ValueError("Expected 16 holdouts")
    for course in {c["course"] for c in holdout.values()}:
        check(folder/(course+".mjb"), frozen["scenes"][course]["sha256"])

    sessions = {}
    _, expected, _ = ev.sources()
    for name, model in models.items():
        path = folder/model["relative_path"]
        check(path, model["sha256"])
        check(folder/name/"meta.txt", model["meta_sha256"])
        if name in NAMES:
            check(root/"models"/name/"perceptive.onnx", model["sha256"])
        else:
            check(path, expected[name])
        sessions[name] = session(path)
        metadata = sessions[name].get_modelmeta().custom_metadata_map
        control = "".join(f"{k}={metadata[k]}\n" for k in ("joint_names", *CONFIG_KEYS)).encode()
        if model_config(sessions[name])[0] != 997 or control != (folder/name/"meta.txt").read_bytes():
            raise ValueError(f"Changed observation or control layout for {name}")
    records, groups = [], {}
    for name in NAMES:
        batch = [r for r in rows if r["actor"] == name and r["case"] in holdout]
        if (len(batch) != 16 or len({r["case"] for r in batch}) != 16
                or any(r[k] != v for r in batch for k, v in holdout[r["case"]].items())):
            raise ValueError("Missing or modified holdout case")
        policy = load_policy(root, checkpoints, name).eval()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            traces = pool.map(lambda row: capture(root, build, models[name], row), batch)
            for row, trace in zip(batch, traces, strict=True):
                records.append(audit_episode(root, row, trace, policy, sessions[name],
                                             sessions["base_"+name[-2:]]))
        groups[name] = summarize(records[-16:])
        print(name, {k: v for k, v in groups[name].items() if k != "phase"}, flush=True)
    check(summary, digest)
    check(folder/"matrix.json", MATRIX)
    return dict(schema=1, matrix_sha256=MATRIX, summary_sha256=digest,
                model_sha256={k: v["sha256"] for k, v in models.items()},
                script_sha256=sha(Path(__file__)), gains_sha256=sha(root/"gains.json"),
                protocol=dict(decision_ms=20, telemetry_ms=2, load_n_ge=20., forecast_ms=100,
                              canonical="Current state at tick-1 and future at tick+49 both recorded",
                              valid="Canonical, alive with no stop/drop, stance >= -0.35 m and both tilts <=25 deg throughout",
                              hold="Current true load persists for 100 ms, matched windows only",
                              position="Ankle x relative to current pelvis. Sole z omitted when stairs included",
                              predictions="predictions/{actor}/{case}.npz for gap only, tick=10*i from i=0",
                              max_delta_rad="Added correction, distinct from temporal max_step_rad"),
                overall=summarize(records), groups=groups,
                scenes={s: summarize([r for r in records if r[0]["scene"] == s])
                        for s in ("gap", "stairs", "flat")},
                profiles={s: summarize([r for r in records if r[0]["profile"] == s])
                          for s in ("clean", "combined")},
                episodes=[row for row, _ in records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_step"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--out", type=Path, default=Path("review/g1-step/replay.json"))
    args = parser.parse_args()
    result = run(args.root, args.build_dir, args.checkpoint_root, args.jobs)
    encoded = json.dumps(result, indent=2, allow_nan=False)+"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        if json.loads(args.out.read_bytes()) != result:
            raise ValueError(f"Refusing to replace a different report: {args.out}")
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
