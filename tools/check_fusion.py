"""Rebuild 96 native trajectories. Audit actions and both edge estimates at identical foot decisions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from fusion_policy import CONTRACT, corrections, filter_history, measure, UNAVAILABLE
from tools import eval_fusion as ev, step_targets
from tools.check_step import actions, phase_labels, EPS
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json


def events(row, telemetry, gaps, raw, smooth, ctl, phase):
    """Geometry is read only after inference. Project the same signed margin on both estimates."""
    labels = phase_labels(telemetry, phase)
    reach = ctl["reach"]
    fused = row["actor"].startswith("fusion_")
    out = []
    for i, j in zip(*np.where(np.abs(reach) > EPS), strict=True):
        require(i > 0 and row["scene"] == "gap" and raw[i, 0] != UNAVAILABLE
                and smooth[i, 0] != UNAVAILABLE, "Unobservable target")
        t = int(i)*10-1
        forward = bool(reach[i, j] > 0)
        side = int(forward)
        margin = .060 if forward else -.070
        used = smooth if fused else raw
        require(abs(float(ctl["goal"][i, j])-float(used[i, side])-margin) < 1.e-5, "Bad goal projection")
        metrics = step_targets.edge_metrics(telemetry["x"][t], raw[i, side], smooth[i, side],
                                           float(raw[i, side])+margin, forward, np.asarray(gaps))
        valid = bool(i < len(labels["valid"]) and labels["valid"][i])
        leg = ("left", "right")[j]
        out.append(dict(actor=row["actor"], case=row["case"], course=row["course"], tick=t+1,
                        profile="noise" if row.get("stress") else row["profile"], foot=leg,
                        correction_rad=float(reach[i, j]), loaded=bool(telemetry[leg+"_support_fz"][t] >= 20),
                        valid=valid, xf_error_mm=float(1000*(phase[i, j, 2]-labels["xf"][i, j])) if valid else None,
                        deployed_margin_mm=metrics["filtered_margin_mm" if fused else "target_margin_mm"], **metrics))
    return out


def audit(row, root, replay, sessions, predictors, gaps):
    import torch
    from tools.export_fusion import predict
    from tools.verify_actor_traces import _history

    frames, default, scale, digest = replay
    dec = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), dec["cmd"], dec["scan"])
    require(np.isfinite(obs).all(), "Nonfinite history")
    raw = measure(obs[:, 934:])
    smooth = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
    name = row["actor"]
    arm, seed = name.split("_")
    edges = smooth if arm == "fusion" else raw
    x = np.column_stack((obs, edges)) if arm == "fusion" else obs
    out = predict(sessions[name], x)
    base = predict(sessions["base_"+seed], obs)
    meta = sessions[name].get_modelmeta().custom_metadata_map
    with torch.inference_mode():
        phase = predictors[seed](torch.from_numpy(obs)).numpy()
    ctl = corrections(phase, obs, edges, float(meta["step_lift_gain"]), float(meta["step_reach_gain"]))
    diag = dict(action=out, base=base, delta_rad=ctl["delta"], phase=phase,
                target_x=np.where(abs(ctl["reach"]) > EPS, ctl["goal"], 0.),
                lift_rad=ctl["lift"], reach_rad=ctl["reach"])
    result = actions(diag, dec["raw_action"], dec["q_des"], default, scale)
    deployed = dec["q_des"] - (default+base*scale)
    result["max_deployed_delta_rad"] = float(np.max(np.abs(deployed)))
    result["max_deployed_error_rad"] = float(np.max(np.abs(deployed-ctl["delta"])))
    require(result["max_deployed_delta_rad"] <= .1401 and result["max_deployed_error_rad"] <= 1e-4,
            "Deployed target differs from expected correction")
    if row["scene"] != "gap":
        require(np.array_equal(base, out) and result["active_frames"] == 0, "Non-gap intervention")
    csv_path = root/"eval"/row["csv"]
    check(csv_path, row["csv_sha256"])
    d = read_csv(csv_path)
    require(len(d) == len(frames), "Mismatched trace")
    targets = events(row, d, gaps, raw, smooth, ctl, phase)
    return dict(actor=name, case=row["case"], scene=row["scene"], trace_sha256=digest,
                profile="noise" if row.get("stress") else row["profile"], **result), targets


def summarize(rows, targets):
    stats = dict(episodes=len(rows), nongap_active_frames=sum(r["active_frames"] for r in rows
                                                               if r["scene"] != "gap"))
    for k in rows[0]:
        if k.startswith("max_"):
            stats[k] = max(r[k] for r in rows)
        if k.endswith(("_frames", "_feet")) or k == "frames":
            stats[k] = sum(r[k] for r in rows)
    require(stats["reach_feet"] == len(targets), "Missing edges")
    stats["targets"] = step_targets.summarize(targets)
    stats["targets"]["deployed_outside"] = sum(t["deployed_margin_mm"] < 0 for t in targets)
    return stats


def run(root, build, dest, jobs):
    import torch
    from tools.check_stride import capture
    from tools.export_fusion import load_predictor, MODELS
    from tools.export_step import session

    torch.set_num_threads(1)
    folder = root/"eval"
    digest = sha(folder/"summary.json")
    doc = json.loads((folder/"summary.json").read_bytes())
    check(folder/"matrix.json", doc["matrix_sha256"])
    frozen = json.loads((folder/"matrix.json").read_bytes())
    cases = ev.matrix()
    require(doc["complete"] and set(doc["models"]) == ev.ACTORS and cases == frozen["protocol"]["cases"],
            "Incomplete protocol")
    ev.stride.old.audit.check_order(doc["episodes"], ev.ACTORS, cases)
    for k in ev.NATIVE:
        check(build/k, frozen["protocol"]["hashes"][k])
    sessions, predictors = {}, {}
    for name, model in doc["models"].items():
        path = folder/model["relative_path"]
        check(path, model["sha256"])
        sessions[name] = session(path)
    for seed, h in MODELS.items():
        model = doc["models"]["fusion_"+seed]
        path = (folder/model["relative_path"]).parent
        manifest = json.loads((path/"manifest.json").read_bytes())
        meta = sessions["fusion_"+seed].get_modelmeta().custom_metadata_map
        require(meta["fusion_contract"] == CONTRACT and manifest["sha256"] == model["sha256"]
                and meta["fusion_source_sha256"] == h == doc["models"]["step_"+seed]["sha256"]
                and meta["fusion_header_sha256"] == manifest["header_sha256"], "Unpinned model")
        check(Path("cpp_deploy/include/edge_history.hpp"), manifest["header_sha256"])
        check(Path("fusion_policy.py"), manifest["reference_sha256"])
        predictors[seed] = load_predictor((path/"phase.pt").read_bytes(), meta["step_phase_sha256"])
    selected = [r for r in doc["episodes"] if r["split"] == "holdout" and not r["actor"].startswith("base_")]
    require(len(selected) == 96, "Incomplete coverage")
    def one(r):
        trace = capture(root, build, doc["models"][r["actor"]], r)
        return audit(r, root, trace, sessions, predictors, frozen["scenes"][r["course"]]["gaps_m"])

    rows, targets = [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for info, points in pool.map(one, selected):
            rows.append(info)
            targets.extend(points)
            if len(rows) % 24 == 0:
                print("Replayed", len(rows), flush=True)
    check(folder/"summary.json", digest)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"targets.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(targets[0]))
        writer.writeheader()
        writer.writerows(targets)
    by_arm = {}
    for arm in ("step", "fusion"):
        for name, noise in (("primary", False), ("noise", True)):
            def collect(data):
                return [r for r in data if r["actor"].startswith(arm+"_") and (r["profile"] == "noise") == noise]
            by_arm[arm+"_"+name] = summarize(collect(rows), collect(targets))
    report = dict(summary_sha256=digest, matrix_sha256=doc["matrix_sha256"],
                  targets_sha256=sha(dest/"targets.csv"), overall=summarize(rows, targets),
                  by_arm=by_arm, episodes=rows)
    # Convert NumPy scalar counts if a platform supplies typed reductions.
    def native(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    report = json.loads(json.dumps(report, allow_nan=False, default=native))
    write_json(dest/"replay.json", report)
    return report["overall"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--dest", type=Path, default=Path("review/g1-fusion"))
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    print(json.dumps(run(args.root, args.build_dir, args.dest, args.jobs)))
