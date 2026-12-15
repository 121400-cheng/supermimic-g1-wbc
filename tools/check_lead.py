"""Cross-check all 192 non-Base holdouts, including untouched stairs, and collect intervention times."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from fusion_policy import filter_history
from tools import eval_lead as ev
from tools.check_step import actions, EPS
from tools.check_stride import capture
from tools.export_fusion import predict
from tools.export_lead import head, ROOT, REVIEW
from tools.export_step import session
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json
from tools.train_touchdown import labels
from tools.verify_actor_traces import _history


def requests(row, d, diag):
    """Join telemetry after inference. Keep every intervention, including unhealthy and censored windows."""
    reach, original, forecast = diag["reach"], diag["request"], diag["contact"]
    idx, foot, delta, x, _ = labels(d, np.arange(10, len(d), 10))
    outcomes = {(int(i)+1, int(j)): (int(t), float(z)) for i, j, t, z in zip(idx, foot, delta, x, strict=True)}
    items = []
    for i, j in np.argwhere(np.abs(reach) > EPS).tolist():
        require(i > 0 and row["scene"] == "gap", "Unexpected trigger")
        tick = i*10
        side = ("left", "right")[j]
        probability = forecast[i, j, :8]
        expected = float(probability @ np.arange(11, 161, 20)/max(1.e-8, float(probability.sum())))
        correction = float(reach[i, j])
        start = abs(reach[i-1, j]) <= EPS or correction*reach[i-1, j] < 0
        event = dict(actor=row["actor"], case=row["case"], tick=tick, foot=side,
                     profile="noise" if row.get("stress") else row["profile"], correction_rad=correction,
                     request_rad=float(original[i, j]), assist_rad=correction-float(original[i, j]),
                     start=bool(start), loaded=bool(d[side+"_support_fz"][tick-1] >= 20),
                     goal_m=float(diag["goal"][i, j]), forecast_ms=expected,
                     probability_160ms=float(probability.sum()), valid=(i, j) in outcomes,
                     load_ms=None, x_error_mm=None, phase100_error_mm=None)
        if event["valid"]:
            delay, target = outcomes[i, j]
            if delay > 0:
                event.update(load_ms=2*delay, x_error_mm=1000*(float(forecast[i, j, 9])-target),
                             phase100_error_mm=1000*(float(diag["phase"][i, j, 2])-target))
        items.append(event)
    return items


def audit(root, build, models, row, sessions, heads):
    actor = row["actor"]
    frames, default, scale, digest = capture(root, build, models[actor], row)
    dec = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), dec["cmd"], dec["scan"])
    edges = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
    packet = np.column_stack((obs, edges))
    base = predict(sessions["base_"+actor[-2:]], obs)
    native = predict(sessions[actor], packet)
    require(np.array_equal(native, dec["raw_action"]), "Native and ONNX diverged")
    with torch.inference_mode():
        diag = {k: v.numpy() for k, v in heads[actor].diagnose(torch.from_numpy(packet),
                                                                torch.from_numpy(base)).items()}
    request, reach = diag["request"], diag["reach"]
    assist = reach-request
    increase = abs(assist) > EPS
    require((np.abs(reach) <= .070001).all() and (abs(assist) <= .020001).all()
            and (abs(assist) <= .5*abs(request)+EPS).all()
            and (request[increase]*assist[increase] > 0).all()
            and (diag["lag"][increase]*assist[increase] > 0).all()
            and (diag["advance"][increase]*assist[increase] > 0).all(), "Unexpected servo direction or magnitude")
    if actor.startswith(("fusion_", "plan_")):
        require(not increase.any(), "Assistance off by contract")
    verification = dict(action=diag["action"], base=base, delta_rad=diag["delta"], phase=diag["phase"],
                        target_x=np.where(abs(reach) > EPS, diag["goal"], 0.),
                        lift_rad=diag["lift"], reach_rad=reach)
    totals = actions(verification, dec["raw_action"], dec["q_des"], default, scale)
    delta = dec["q_des"]-(default+base*scale)
    err = float(np.max(abs(delta-diag["delta"])))
    require(err <= 1e-4 and np.abs(delta).max() <= .1401, "C++ target mismatch")
    if row["scene"] != "gap":
        require(totals["active_frames"] == 0 and np.array_equal(native, base), "Non-gap change")
    path = root/"eval"/row["csv"]
    check(path, row["csv_sha256"])
    telemetry = read_csv(path)
    require(len(telemetry) == len(frames), "Telemetry length mismatch")
    events = requests(row, telemetry, diag)
    require(len(events) == totals["reach_feet"], "Lost request")
    return dict(actor=actor, case=row["case"], scene=row["scene"],
                profile="noise" if row.get("stress") else row["profile"], trace_sha256=digest,
                assisted_feet=int(increase.sum()), max_assist_rad=float(np.abs(assist).max()),
                max_deployed_delta_rad=float(abs(delta).max()), max_deployed_error_rad=err,
                max_onnx_error=0., **totals), events


def summarize(rows, events):
    out = dict(episodes=len(rows), nongap_active_frames=sum(r["active_frames"] for r in rows if r["scene"] != "gap"))
    for key in rows[0]:
        if key.startswith("max_"):
            out[key] = max(r[key] for r in rows)
        elif key == "frames" or key.endswith(("_frames", "_feet")):
            out[key] = sum(r[key] for r in rows)
    good = [e for e in events if e["valid"]]
    landed = [e for e in good if e["load_ms"] is not None]
    starts = [e for e in landed if e["start"]]
    def mean_abs(values):
        return float(np.mean(np.abs(values))) if values else None

    out["targets"] = dict(requests=len(events), starts=sum(e["start"] for e in events),
                          loaded=sum(e["loaded"] for e in events), valid=len(good), landings=len(landed),
                          no_load=len(good)-len(landed), valid_starts_with_load=len(starts),
                          median_start_to_load_ms=float(np.median([e["load_ms"] for e in starts])) if starts else None,
                          x_mae_mm=mean_abs([e["x_error_mm"] for e in landed]),
                          phase100_mae_mm=mean_abs([e["phase100_error_mm"] for e in landed]),
                          time_mae_ms=mean_abs([e["forecast_ms"]-e["load_ms"] for e in landed]))
    return out


def run(root, build, review, jobs):
    torch.set_num_threads(1)
    folder = root/"eval"
    source = folder/"summary.json"
    digest = sha(source)
    report = json.loads(source.read_bytes())
    check(folder/"matrix.json", report["matrix_sha256"])
    protocol = json.loads((folder/"matrix.json").read_bytes())["protocol"]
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
            if arm != "fusion":
                manifest = json.loads((path.parent/"manifest.json").read_bytes())
                require(manifest["sha256"] == info["sha256"] and
                        all(manifest[k] == v for k, v in provenance.items()), "Changed predictor or calibration")
    subset = [r for r in report["episodes"] if r["split"] == "holdout" and not r["actor"].startswith("base_")]
    require(len(subset) == 192, "Incomplete replay")
    rows, events = [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for r, items in pool.map(lambda row: audit(root, build, report["models"], row, sessions, heads), subset):
            rows.append(r)
            events.extend(items)
            if len(rows) % 24 == 0:
                print("Completed", len(rows), flush=True)
    check(source, digest)
    with (review/"targets.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    groups = {}
    for arm in ev.ROLES[1:]:
        for split in ("primary", "noise"):
            def select(items):
                return [r for r in items if r["actor"].startswith(arm+"_")
                        and (r["profile"] == "noise") == (split == "noise")]
            groups[arm+"_"+split] = summarize(select(rows), select(events))
    summary = dict(summary_sha256=digest, matrix_sha256=report["matrix_sha256"],
                   targets_sha256=sha(review/"targets.csv"), overall=summarize(rows, events),
                   episodes=rows, by_arm=groups)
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
