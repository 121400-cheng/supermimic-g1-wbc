"""Offline single-decision ablation. Remove one foot's reach for one 20 ms decision only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import eval_fusion as ev
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json

MINIMUM_RAD = .010
HORIZON = 80  # 160 ms at 500 Hz


def select(events):
    """First unloaded request >=10 mrad. Resolve ties by magnitude, then foot."""
    eligible = [r for r in events if r["loaded"] == "False" and abs(float(r["correction_rad"])) >= MINIMUM_RAD]
    return min(eligible, key=lambda r: (int(r["tick"]), -abs(float(r["correction_rad"])), r["foot"]),
               default=None)


def remove_reach(action, scale, side, radians):
    """Undo just the +/- reach term. Preserve the lift and all other actuator targets."""
    result = action.copy()
    hip = {"left": 0, "right": 6}[side]
    result[hip] += radians/scale[hip]
    result[hip+4] -= radians/scale[hip+4]
    return result


def ablation(path, original, replacement, dest):
    """Temporary test instrument keyed by the exact 29-float output, never a deployable model."""
    import onnx
    from onnx import helper, numpy_helper

    graph_model = onnx.load(path)
    graph = graph_model.graph
    require(graph.node[-1].output[0] == "actions" and graph.node[-1].op_type == "Where", "Wrong graph")
    graph.node[-1].output[0] = "unmodified"
    for k, v in (("key", original[None]), ("without_reach", replacement[None]),
                 ("zero", np.zeros(1, np.float32))):
        graph.initializer.append(numpy_helper.from_array(v, "probe_"+k))
    for op, inputs, output in [
        ("Sub", ["unmodified", "probe_key"], "probe_delta"),
        ("Abs", ["probe_delta"], "probe_abs"),
        ("ReduceMax", ["probe_abs"], "probe_max"),
        ("Equal", ["probe_max", "probe_zero"], "probe_match"),
        ("Where", ["probe_match", "probe_without_reach", "unmodified"], "actions"),
    ]:
        graph.node.append(helper.make_node(op, inputs, [output]))
    onnx.checker.check_model(graph_model)
    onnx.save(graph_model, dest)


def response(actual, muted, tick, side, sign):
    """Signed ankle travel in the requested direction. Count support at the end of a physical step."""
    require(tick > 0 and tick % 10 == 0 and np.array_equal(actual[:tick], muted[:tick]),
            "Non-identical state before test pulse")
    n = min(HORIZON, len(actual)-tick, len(muted)-tick)
    require(n > 0 and actual[side+"_support_fz"][tick-1] < 20, "Missing or loaded swing")
    x = side+"_ankle_x"
    travel = 1000*sign*(actual[x][tick:tick+n]-muted[x][tick:tick+n])
    loaded = np.flatnonzero(actual[side+"_support_fz"][tick:tick+n] >= 20)
    first = int(loaded[0]) if len(loaded) else None
    peak = int(np.argmax(travel))
    hit = (actual["left_wall"]+actual["right_wall"]+actual["left_pit"]+actual["right_pit"]) > 0
    return dict(window_ms=n*2, prior_hit=bool(hit[:tick].any()), hit_in_window=bool(hit[tick:tick+n].any()),
                peak_ms=2*(peak+1), peak_mm=float(travel[peak]), peak_at_limit=bool(peak == n-1),
                load_ms=2*(first+1) if first is not None else None,
                at_load_mm=float(travel[first]) if first is not None else None,
                **{f"at_{ms}_mm": float(travel[ms//2-1]) if ms <= n*2 else None for ms in (20, 60, 100, 160)})


def summarize(rows):
    complete = [r for r in rows if r["eligible"] and r["window_ms"] == HORIZON*2]
    def metric(key):
        values = [r[key] for r in complete if r[key] is not None]
        return dict(n=len(values), median=float(np.median(values)) if values else None,
                    positive=sum(x > 0 for x in values))
    return dict(n=len(rows), eligible=sum(r["eligible"] for r in rows), complete=len(complete),
                prior_hit=sum(r["prior_hit"] for r in complete), at_limit=sum(r["peak_at_limit"] for r in complete),
                by_time={k: metric(k) for k in ("at_20_mm", "at_60_mm", "at_100_mm", "at_160_mm",
                                                "peak_ms", "peak_mm", "load_ms", "at_load_mm")})


def probe(root, build, models, r, event, ref_hash):
    from cpp_deploy.run_sil import TRACE
    from fusion_policy import filter_history
    from tools.check_stride import capture
    from tools.export_fusion import predict
    from tools.export_step import session
    from tools.verify_actor_traces import _history

    name = r["actor"]
    folder = root/"eval"
    model = folder/models[name]["relative_path"]
    result = dict(actor=name, case=r["case"], profile=r["profile"], eligible=event is not None)
    if event is None:
        return result
    tick, side, rad = int(event["tick"]), event["foot"], float(event["correction_rad"])
    frames, default, scale, digest = capture(root, build, models[name], r)
    require(ref_hash == digest, "Unmatched source capture")
    actual = read_csv(folder/r["csv"])
    key = frames["raw_action"][tick].copy()
    replacement = remove_reach(key, scale, side, rad)
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        graph = temp/"instrument.onnx"
        ablation(model, key, replacement, graph)
        def run(dest):
            dest.mkdir()
            trial = dict(r, duration_s=(tick+HORIZON)*.002, flags=[*r["flags"], "--trace", str(dest/"trace")])
            stdout = ev.stride.old.simulate(build, folder, graph, folder/name/"meta.txt",
                                             trial, dest/"muted.csv", dest/"servo.json")
            return dict(cpp=stdout, csv_sha256=sha(dest/"muted.csv"), servo_sha256=sha(dest/"servo.json"),
                        trace_sha256=sha(dest/"trace"))
        first = temp/"first"
        stamps = run(first)
        require(run(temp/"replicate") == stamps, "Non-repeatable branch")
        alt = np.fromfile(first/"trace", dtype=TRACE)
        muted = read_csv(first/"muted.csv")
        require(len(alt) == len(muted) and len(alt) > tick and np.array_equal(frames[:tick], alt[:tick]),
                "Changed trace before intervention")
        dec = alt[::10]
        obs = pack(_history(alt, alt["raw_action"], default), dec["cmd"], dec["scan"])
        smooth = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
        expected = predict(session(model), np.column_stack((obs, smooth)))
        hits = np.flatnonzero((expected == key).all(1))
        require(hits.tolist() == [tick//10], "Missing or repeated trigger")
        expected[tick//10] = replacement
        require(np.array_equal(dec["raw_action"], expected), "Other decisions changed on same history")
        diff = (frames["q_des"][tick]-alt["q_des"][tick])
        hip = 0 if side == "left" else 6
        intended = np.zeros(29)
        intended[[hip, hip+4]] = [-rad, rad]
        require(float(np.abs(diff-intended).max()) < 1.e-6, "Wrong pulse")
        return dict(**result, tick=tick, foot=side, reach_rad=rad, source_trace_sha256=digest,
                    test_graph_sha256=sha(graph), **stamps, **response(actual, muted, tick, side, np.sign(rad)))


def run(root, build, out, jobs):
    proof = json.loads((out/"replay.json").read_bytes())
    folder = root/"eval"
    check(folder/"summary.json", proof["summary_sha256"])
    check(folder/"matrix.json", proof["matrix_sha256"])
    check(out/"targets.csv", proof["targets_sha256"])
    doc = json.loads((folder/"summary.json").read_bytes())
    matrix = json.loads((folder/"matrix.json").read_bytes())
    for name in ev.NATIVE:
        check(build/name, matrix["protocol"]["hashes"][name])
    trace = {(r["actor"], r["case"]): r["trace_sha256"] for r in proof["episodes"]}
    with (out/"targets.csv").open(encoding="utf-8", newline="") as f:
        events = list(csv.DictReader(f))
    selected = [r for r in doc["episodes"] if r["split"] == "holdout" and r["scene"] == "gap"
                and not r.get("stress") and r["actor"].startswith("fusion_")]
    require(len(selected) == len({(r["actor"], r["case"]) for r in selected}) == 20, "Incomplete source panel")

    def one(row):
        key = row["actor"], row["case"]
        event = select(e for e in events if (e["actor"], e["case"]) == key)
        return probe(root, build, doc["models"], row, event, trace[key])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, selected))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out/"pulse.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(method="First unloaded foot reaching at least 10 mrad. Remove only that foot's reach "
                         "for one 20 ms policy command, then close the loop. Positive is requested direction. "
                         "Load is first sample >=20 N on the original branch. Maxima use the 160 ms window.",
                  scope="Post-hoc simulated closed-loop sensitivity, including feedback and later contacts.",
                  branch_repeats=2, minimum_rad=MINIMUM_RAD, replay_sha256=sha(out/"replay.json"),
                  csv_sha256=sha(out/"pulse.csv"), source_sha256=sha(Path(__file__)), all=summarize(rows),
                  by_profile={p: summarize([r for r in rows if r["profile"] == p]) for p in ("combined", "clean")})
    write_json(out/"pulse.json", report)
    print(json.dumps(report["all"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-fusion"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.root, args.build_dir, args.out, args.jobs)
