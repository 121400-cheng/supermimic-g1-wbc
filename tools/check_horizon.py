"""Replay each new non-Base trajectory and audit the deployed action and causal forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from fusion_policy import filter_history
from horizon_policy import PITCH, MAX_SLEW, MAX_INNER
from lead_policy import channel
from tools import eval_horizon as ev
from tools.check_step import actions, EPS
from tools.check_stride import capture
from tools.export_fusion import predict
from tools.export_horizon import head, ROOT, REVIEW, read
from tools.export_step import session
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json
from tools.train_touchdown import labels
from tools.verify_actor_traces import _history


def alternatives(d, measured, controller, deviating):
    """Compare native first steps to *all* feasible Torch candidates on discrepant legs.

    Multiple plans can share a first step. A minimum cost difference is only a lower
    bound, and cannot identify the ONNX graph's internal index.
    """
    records = []
    for i, j in np.argwhere(deviating).tolist():
        lift = d["nominal_lift"][i, j]*controller.lift_basis.numpy()[:, 0]
        reach = d["nominal_reach"][i, j]*controller.reach_basis.numpy()[:, 0]
        first = np.column_stack((-.5*lift-reach, lift, -.5*lift+reach))
        error = abs(first-measured[i, j]).max(axis=1)
        matches = (error <= EPS) & d["feasible"][i, j]
        costs = d["cost"][i, j]
        records.append(dict(tick=i*10, leg=j, torch_choice=int(d["choice"][i, j]),
                            torch_cost=float(d["score"][i, j]), matching_first_steps=np.flatnonzero(matches).tolist(),
                            min_cost_gap=float(costs[matches].min()-d["score"][i, j]) if matches.any() else None,
                            nearest_rad=float(error.min()), measured_rad=measured[i, j].tolist(),
                            torch_rad=first[d["choice"][i, j]].tolist()))
    return records


def check_plan(d, actual, previous, scale, controller):
    """Reconstruct selected sequences and check actual first target, including Base's own jump."""
    chosen = d["choice"][..., None]
    feasible = d["feasible"]
    winner = np.take_along_axis(feasible, chosen, axis=-1)
    best = np.where(feasible, d["cost"], np.inf).min(axis=-1)
    require(feasible[..., 0].all() and winner.all() and np.array_equal(best, d["score"]), "Invalid MPC winner")
    jump = np.abs(((actual-previous)*scale)[:, PITCH].reshape(-1, 2, 3))
    excess = jump - np.maximum(MAX_SLEW, np.abs(d["previous_step"]))
    lift = d["nominal_lift"][..., None]*controller.lift_basis.numpy()[d["choice"]]
    reach = d["nominal_reach"][..., None]*controller.reach_basis.numpy()[d["choice"]]
    require(np.array_equal(lift[..., 0], d["lift"]) and np.array_equal(reach[..., 0], d["reach"]),
            "Selected sequence not applied")
    slew = max(float(np.abs(np.diff(q, axis=-1)).max()) for q in (lift, -.5*lift-reach, -.5*lift+reach))
    require(excess.max() <= EPS and slew <= MAX_INNER, "MPC slew violation")
    return dict(max_excess_rad=float(excess.max(initial=0.)), max_inner_slew_rad=slew,
                limited_feet=int((~feasible).any(-1).sum()), optimal_nonzero_feet=int((d["choice"] != 0).sum()),
                choice_counts=np.bincount(d["choice"].flatten(), minlength=49).tolist())


def interval_counts(telemetry, d, peer):
    idx, side, delay, x, _ = labels(telemetry, np.arange(10, len(telemetry), 10))
    event = delay > 0
    i, j = idx[event]+1, side[event]
    radius = d["radius"][i, j]
    miss = np.maximum(abs(peer[i, j, 9]-x[event]), abs(d["contact"][i, j, 9]-x[event]))
    covered = miss <= radius
    high = radius > .040
    return dict(events=len(i), covered=int(covered.sum()), high_events=int(high.sum()),
                high_covered=int((covered & high).sum()), free_windows=len(idx))


@torch.inference_mode()
def audit(root, build, models, row, sessions, heads):
    actor = row["actor"]
    frames, default, scale, digest = capture(root, build, models[actor], row)
    dec = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), dec["cmd"], dec["scan"])
    edges = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
    packet = np.column_stack((obs, edges))
    base = predict(sessions["base_"+actor[-2:]], obs)
    actual = predict(sessions[actor], packet)
    require(np.array_equal(actual, dec["raw_action"]), "Native and ONNX diverged")
    model, tx = heads[actor], torch.from_numpy(packet)
    d = {k: v.numpy() for k, v in model.diagnose(tx, torch.from_numpy(base)).items()}
    v = dict(action=d["action"], base=base, delta_rad=d["delta"], phase=d["phase"],
             target_x=np.where(abs(d["reach"]) > EPS, d["goal"], 0.),
             lift_rad=d["lift"], reach_rad=d["reach"])
    # Keep the strict cross-runtime errors even if a discrete winner changes.
    # Check Torch structure independently, then check the native tensor without
    # substituting the Torch action for the one sent to the servo.
    totals = actions(v, d["action"], default+d["action"]*scale, default, scale)
    raw_errors = abs(actual-d["action"])
    measured = (actual-base)*scale
    pitch = measured[:, PITCH].reshape(-1, 2, 3)
    require(np.array_equal(np.delete(actual, PITCH, 1), np.delete(base, PITCH, 1))
            and abs(pitch.sum(-1)).max() <= EPS and abs(pitch[..., 1]).max() <= .125001
            and abs(.5*(pitch[..., 2]-pitch[..., 0])).max() <= .070001
            and abs(dec["q_des"]-(default+actual*scale)).max() <= EPS, "Native action support or target mismatch")
    totals.update(max_actor_error=float(raw_errors.max()),
                  max_target_error_rad=float(abs(default+d["action"]*scale-dec["q_des"]).max()),
                  divergent_frames=int((raw_errors.max(1) > 1e-4).sum()),
                  native_active_frames=int((abs(measured).max(1) > EPS).sum()))
    delta = dec["q_des"]-(default+base*scale)
    err = float(np.max(abs(delta-d["delta"])))
    require(abs(delta).max() <= .1401 and abs(d["reach"]).max() <= .070001
            and abs(d["lift"]).max() <= .125001 and (d["weight"] >= 0).all()
            and (d["weight"] <= 1).all(), "Unexpected deployed delta or attenuation")
    if model.use_mpc:
        totals.update(check_plan(d, actual, obs[:, 901:930], scale, model.mpc))
        deviating = raw_errors[:, PITCH].reshape(-1, 2, 3).max(2) > 1e-4
        totals["differences"] = alternatives(d, pitch, model.mpc, deviating)
    if row["scene"] != "gap":
        require(totals["active_frames"] == 0 and np.array_equal(actual, base), "Non-gap change")
    else:
        path = root/"eval"/row["csv"]
        check(path, row["csv_sha256"])
        telemetry = read_csv(path)
        require(len(telemetry) == len(frames), "Telemetry length mismatch")
        totals.update(interval_counts(telemetry, d, model.peer(tx[:, :997]).numpy()))
        # Re-score the common 40 ms model with the actual emitted command, even on ablated arms.
        command = torch.from_numpy(actual*scale)
        pred = model.lead.servo_state(tx, command)[0]
        residual = model.dynamics(tx[:, :997], command)
        raw = channel(tx[2:, 321:350])-pred[:-2]
        corrected = raw-residual[:-2]
        require(residual.abs().max() <= .060001, "Residual magnitude exceeded")
        totals.update(samples=raw.numel(), arx_sse=float(raw.double().square().sum()),
                      residual_sse=float(corrected.double().square().sum()),
                      max_residual_error_rad=float(corrected.abs().max()),
                      requested_feet=int((abs(d["intent"]) > EPS).sum()),
                      withdrawn_feet=int(((abs(d["intent"]) > EPS) & (d["weight"] == 0)).sum()))
    return dict(actor=actor, case=row["case"], scene=row["scene"],
                profile="noise" if row.get("stress") else row["profile"], trace_sha256=digest,
                max_deployed_delta_rad=float(abs(delta).max()), max_deployed_error_rad=err,
                max_onnx_error=0., **totals)


def summarize(rows):
    out = dict(episodes=len(rows), nongap_active_frames=sum(r["active_frames"] for r in rows if r["scene"] != "gap"))
    for key in set().union(*(r.keys() for r in rows)):
        values = [r[key] for r in rows if key in r]
        if key.startswith("max_"):
            out[key] = max(values)
        elif key.endswith(("_frames", "_feet", "_sse")) or key in (
                "frames", "events", "covered", "high_events", "high_covered", "free_windows", "samples"):
            out[key] = sum(values)
        elif key == "choice_counts":
            out[key] = np.sum(values, axis=0).tolist()
    for prefix in ("", "high_"):
        n = out[prefix+"events"]
        out[prefix+"coverage"] = out[prefix+"covered"]/n if n else None
    for prefix in ("arx", "residual"):
        out[prefix+"_rmse_mrad"] = 1000*(out[prefix+"_sse"]/out["samples"])**.5
    return dict(sorted(out.items()))


def run(root, build, review, jobs):
    torch.set_num_threads(1)
    folder = root/"eval"
    source = folder/"summary.json"
    digest = sha(source)
    report = read(source)
    check(folder/"matrix.json", report["matrix_sha256"])
    protocol = read(folder/"matrix.json")["protocol"]
    require(report["complete"] and set(report["models"]) == ev.ACTORS and ev.matrix() == protocol["cases"],
            "Require all arms")
    ev.stride.old.audit.check_order(report["episodes"], ev.ACTORS, ev.matrix())
    for key in ev.NATIVE:
        check(build/key, protocol["hashes"][key])
    sessions, heads = {}, {}
    for name, info in report["models"].items():
        path = folder/info["relative_path"]
        check(path, info["sha256"])
        sessions[name] = session(path)
        arm, seed = name.split("_")
        if arm != "base":
            heads[name], provenance = head(root, review, arm, seed)
            if arm != "lead":
                manifest = read(path.parent/"manifest.json")
                require(manifest["sha256"] == info["sha256"] and
                        all(manifest[k] == v for k, v in provenance.items()), "Changed model or calibration")
    subset = [r for r in report["episodes"] if r["split"] == "holdout" and not r["actor"].startswith("base_")]
    require(len(subset) == 384, "Incomplete replay")
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(lambda row: audit(root, build, report["models"], row, sessions, heads), subset):
            rows.append(r)
            if len(rows) % 24 == 0:
                print("Completed", len(rows), flush=True)
    check(source, digest)
    groups = {}
    for arm in ev.ROLES[1:]:
        for split in ("primary", "noise"):
            groups[arm+"_"+split] = summarize([r for r in rows if r["actor"].startswith(arm+"_")
                                              and (r["profile"] == "noise") == (split == "noise")])
    summary = dict(summary_sha256=digest, matrix_sha256=report["matrix_sha256"],
                   overall=summarize(rows), episodes=rows, by_arm=groups)
    write_json(review/"replay.json", summary)
    return summary["overall"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.build_dir, args.review, args.jobs)))
