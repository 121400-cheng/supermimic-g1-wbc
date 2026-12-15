"""Rebuild actual Relay packets. Audit ONNX parity, selected constraints and same-input ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cpp_deploy.run_sil import TRACE
from fusion_policy import filter_history
from horizon_policy import PITCH, MAX_SLEW, MAX_INNER
from relay_policy import bias_for
from tools import eval_relay as ev
from tools.export_fusion import predict
from tools.export_horizon import model_path
from tools.export_relay import head
from tools.export_step import session
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json
from tools.verify_actor_traces import _history

EPS = 1.e-6


def packets(root, row):
    folder = root/"eval"
    path = folder/row["trace"]
    check(path, row["trace_sha256"])
    frames = np.fromfile(path, dtype=TRACE)
    require(len(frames) == row["ticks"] and np.array_equal(frames["now_us"], np.arange(len(frames))*2000),
            "Physical clock mismatch")
    meta = folder/row["actor"]/"meta.txt"
    check(meta, ev.prior.CONTROL_SHA)
    data = dict(line.split("=", 1) for line in meta.read_text().splitlines() if "=" in line)
    default, scale = [np.fromstring(data[k], sep=",", dtype=np.float32)
                      for k in ("default_joint_pos", "action_scale")]
    dec = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), dec["cmd"], dec["scan"])
    edges = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
    x = np.column_stack((obs, edges))
    return x, dec["raw_action"].copy(), dec["q_des"].copy(), default, scale


def selected(v, index):
    return v.gather(2, index).squeeze(2)


def diagnostics(policy, tx, ref, action, scale):
    """The argument of the MPC is recomputed, not read from a hidden simulation field."""
    d = policy.diagnose(tx, ref)
    mpc = policy.source.mpc
    best = d["winner"]
    require(selected(d["feasible"], best).all() and d["feasible"][..., 0].all(), "Infeasible plan")
    chosen = selected(d["cost"], best)
    maximum = torch.where(d["feasible"], d["lifts"], torch.zeros_like(d["lifts"])).amax(-1)
    require(torch.equal(d["first_lift"], maximum), "Failed to preserve feasible lift")
    eligible = d["feasible"] & (d["lifts"] >= maximum.unsqueeze(2))
    minimum = torch.where(eligible, d["cost"], torch.inf).amin(2)
    require((chosen <= minimum+1.e-5*(1.+minimum.abs())).all(), "Outside near-minimum band")
    lift = d["lift"].unsqueeze(-1)*mpc.lift_basis[best.squeeze(-1)]
    reach = d["reach"].unsqueeze(-1)*mpc.reach_basis[best.squeeze(-1)]
    internal = bias_for(lift, reach).diff(dim=2).abs().max().item()
    actual = torch.from_numpy(action)
    applied = (actual-ref)*scale
    pitch = applied[:, PITCH].reshape(-1, 2, 3)
    jumps = ((actual-tx[:, 901:930])*scale)[:, PITCH].reshape(-1, 2, 3).abs()
    excess = float((jumps-d["step"].abs().clamp_min(MAX_SLEW)).clamp_min(0).max())
    require(internal <= MAX_INNER and excess <= EPS and pitch.sum(-1).abs().max() <= EPS
            and applied[:, [i for i in range(29) if i not in PITCH]].abs().max() == 0,
            "Unexpected pitch support or rate")
    # When a constraint lands exactly on a bound, first-step reconstruction can
    # change the last bit. Count raw and >1e-6 rad material rejections separately.
    actual_allowed = policy.guard(tx, ref, pitch.unsqueeze(2)).squeeze(2)
    nominal = bias_for(d["lifts"], d["reaches"])
    close = (nominal-pitch.unsqueeze(2)).abs().amax(-1) <= EPS
    realizable = (close & d["feasible"]).any(2)
    alt = d["no_guard"]
    changed = ((selected(d["lifts"], alt)-d["first_lift"]).abs() > EPS) | (
               (selected(d["reaches"], alt)-d["first_reach"]).abs() > EPS)
    changed_by_switch = policy.source.mpc.assess(tx, policy.source.lead.phase(tx[:, :997]),
        policy.source.lead.touchdown(tx[:, :997]), d["goal"], d["lift"], d["reach"], d["step"])["cost"]
    from relay_policy import choose
    no_switch = choose(changed_by_switch, d["feasible"], d["lifts"], True)
    different = ((selected(d["lifts"], no_switch)-d["first_lift"]).abs() > EPS) | (
                 (selected(d["reaches"], no_switch)-d["first_reach"]).abs() > EPS)
    raw_error = (d["action"]-actual).abs().amax(1)
    nominal_height = d["height"] > EPS
    return dict(max_actor_error=float(raw_error.max()), max_correction_rad=float(applied.abs().max()),
                max_inner_slew_rad=internal, max_slew_excess_rad=excess,
                cross_runtime_frames=int((raw_error > ev.SCREEN["max_action_error"]).sum()),
                divergent_ticks=(torch.nonzero(raw_error > ev.SCREEN["max_action_error"]).flatten()*10).tolist(),
                actuator_excluded_feet=int((d["slew_ok"] & ~d["torque_ok"]).any(2).sum()),
                actuator_changed_feet=int(changed.sum()), switch_changed_feet=int(different.sum()),
                observed_guard_rejections=int((~actual_allowed).sum()), unaccounted_feet=int((~realizable).sum()),
                proposed_lift_feet=int(nominal_height.sum()),
                protected_full_feet=int((nominal_height & (d["first_lift"] == d["height"])).sum()),
                weighted_lift_restored_feet=int((nominal_height & (d["first_lift"] > d["height"]*d["weight"]+EPS)).sum()),
                active_frames=int((applied.abs().amax(1) > EPS).sum()),
                fallback_frames=int((~d["valid"]).sum()))


def summarize(items):
    result = dict(episodes=len(items))
    for k in items[0]:
        if k.startswith("max_"):
            result[k] = max(r[k] for r in items)
        elif k.endswith(("_feet", "_frames", "_rejections")) or k == "frames":
            result[k] = sum(r[k] for r in items)
    return result


@torch.inference_mode()
def run(root, review):
    torch.set_num_threads(1)
    source = root/"eval/summary.json"
    checksum = sha(source)
    doc = ev.read(source)
    check(root/"eval/matrix.json", doc["matrix_sha256"])
    require(doc["complete"] and set(doc["models"]) == set(ev.NAMES), "Incomplete campaign")
    ev.prior.stride.old.audit.check_order(doc["episodes"], set(ev.NAMES), ev.matrix())
    results = []
    for s in ev.SEEDS:
        name = "relay_"+s
        folder = root/"models"/name
        policy, info = head("relay", s, review)
        check(folder/"manifest.json", doc["models"][name]["manifest_sha256"])
        manifest = ev.read(folder/"manifest.json")
        require(all(manifest[k] == v for k, v in info.items()), "Relay provenance mismatch")
        check(folder/"perceptive.onnx", doc["models"][name]["sha256"])
        native, base = session(folder/"perceptive.onnx"), session(model_path("base_"+s))
        for r in doc["episodes"]:
            if r["actor"] != name:
                continue
            x, actual, target, default, scale = packets(root, r)
            reference = predict(base, x[:, :997])
            require(np.array_equal(predict(native, x), actual), "ONNX and C++ disagree")
            require(np.max(abs(target-(default+actual*scale))) < EPS, "Unmatched command")
            if r["scene"] != "gap":
                require(np.array_equal(actual, reference), "Non-gap intervention")
            stats = diagnostics(policy, torch.from_numpy(x), torch.from_numpy(reference), actual, torch.from_numpy(scale))
            results.append(dict(actor=name, case=r["case"], frames=len(x), trace_sha256=r["trace_sha256"],
                                stratum="regression" if r["split"] == "regression" else
                                "noise" if r.get("stress") else "primary", scene=r["scene"], **stats))
        print(name, len(results), flush=True)
    check(source, checksum)
    require(len(results) == 48, "Missing Relay trajectory")
    groups = {s: summarize([r for r in results if r["stratum"] == s and r["scene"] == "gap"])
              for s in ("regression", "primary", "noise")}
    out = dict(summary_sha256=checksum, matrix_sha256=doc["matrix_sha256"], overall=summarize(results),
               native_onnx_exact=True, gap=groups, episodes=results,
               scope="All Relay episodes. Same-history first steps use 1e-6 rad. Counts of changed feet compare "
                     "the winning first action after removing just one term. No causal outcome interpretation.")
    write_json(review/"replay.json", out)
    print(json.dumps(out["overall"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--review", type=Path, default=ev.REVIEW)
    args = p.parse_args()
    run(args.root, args.review)
