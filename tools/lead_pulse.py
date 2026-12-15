"""Post-hoc one-command reach ablations on the matched G1 Lead holdout gaps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import eval_lead as study, fusion_pulse as pulse
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json

ARMS = ("fusion", "plan", "servo", "lead")
ASSIST_ARMS = ("servo", "lead")
ASSIST_MIN = .005
WINDOW = 2*pulse.HORIZON
METRICS = ("before_load_mm", "at_first_load_mm", "at_load_mm", "at_muted_load_mm",
           "pre_20_mm", "pre_60_mm", "pre_100_mm", "at_100_mm", "peak_mm")


def select(events, withdrawn):
    if withdrawn == "reach":
        return pulse.select(events)
    require(withdrawn == "assist", "Unknown intervention")
    eligible = [e for e in events if e["loaded"] == "False" and abs(float(e["assist_rad"])) >= ASSIST_MIN]
    return min(eligible, key=lambda e: (int(e["tick"]), -abs(float(e["assist_rad"])), e["foot"]), default=None)


def amount(event, withdrawn):
    reach = float(event["correction_rad"])
    if withdrawn == "reach":
        require(pulse.MINIMUM_RAD <= abs(reach) <= .070001, "Invalid reach")
        return reach
    request, assist = float(event["request_rad"]), float(event["assist_rad"])
    require(withdrawn == "assist" and ASSIST_MIN <= abs(assist) <= .020001
            and abs(assist) <= .5*abs(request)+1.e-6 and request*assist > 0
            and abs(reach) <= .070001 and abs(reach-assist-request) <= 1.e-7, "Invalid assist decomposition")
    return assist


def response(actual, muted, tick, side, sign):
    """Measure both branches on a shared clock up to the shorter observation window."""
    result = pulse.response(actual, muted, tick, side, sign)
    n = result["window_ms"]//2
    x, force = side+"_ankle_x", side+"_support_fz"
    a, b = (data[tick:tick+n] for data in (actual, muted))
    require(all(np.isfinite(data[k]).all() for data in (a, b) for k in (x, force)), "Nonfinite response")
    signed = 1000*sign*(a[x]-b[x])
    hits = np.flatnonzero(b[force] >= 20)
    original = result["load_ms"]
    alternate = int(2*(hits[0]+1)) if len(hits) else None
    first = min((ms for ms in (original, alternate) if ms is not None), default=None)
    if original is None or alternate is None:
        order = "neither" if first is None else "muted_only" if original is None else "original_only"
    else:
        order = "same" if original == alternate else "original_first" if original < alternate else "muted_first"

    def at(ms):
        return float(signed[ms//2-1]) if ms else None

    result.update(muted_load_ms=alternate, first_load_ms=first, load_order=order,
                  before_load_mm=at(first-2) if first else None, at_first_load_mm=at(first),
                  at_muted_load_mm=at(alternate), truncated=n < pulse.HORIZON,
                  early_load=first is not None and first <= 20)
    for ms in (20, 60, 100):
        result[f"pre_{ms}_mm"] = result[f"at_{ms}_mm"] if first is None or ms < first else None
    return result


def check_intervention(original, replacement, replayed, actual, decision):
    """Only one muted decision may differ from the intact graph on the muted history."""
    hits = np.flatnonzero((replayed == original).all(axis=1))
    require(hits.tolist() == [decision], "Missing or repeated trigger")
    expected = replayed.copy()
    expected[decision] = replacement
    require(np.array_equal(actual, expected), "Other decisions changed on the same history")


def probe(root, build, models, row, event, digest, withdrawn="reach"):
    """Use Fusion's test graph and also inspect the muted forces before the temporary logs expire."""
    from cpp_deploy.run_sil import TRACE
    from fusion_policy import filter_history
    from tools.check_stride import capture
    from tools.export_fusion import predict
    from tools.export_step import session
    from tools.verify_actor_traces import _history

    actor = row["actor"]
    result = dict(actor=actor, case=row["case"], profile=row["profile"], withdrawn=withdrawn,
                  eligible=event is not None)
    if event is None:
        return result
    tick, side, rad = int(event["tick"]), event["foot"], amount(event, withdrawn)
    require(0 < tick < row["ticks"] and tick % 10 == 0 and side in ("left", "right"), "Invalid pulse")
    folder = root/"eval"
    model = folder/models[actor]["relative_path"]
    frames, default, scale, source = capture(root, build, models[actor], row)
    require(digest == source, "Reference trace differs")
    actual = read_csv(folder/row["csv"])
    key = frames["raw_action"][tick].copy()
    replacement = pulse.remove_reach(key, scale, side, rad)
    with tempfile.TemporaryDirectory() as temp:
        graph = Path(temp)/"probe.onnx"
        pulse.ablation(model, key, replacement, graph)

        def branch(dest):
            dest.mkdir()
            trial = dict(row, duration_s=(tick+pulse.HORIZON)*.002,
                         flags=[*row["flags"], "--trace", str(dest/"trace")])
            stdout = study.stride.old.simulate(build, folder, graph, folder/actor/"meta.txt",
                                               trial, dest/"muted.csv", dest/"servo.json")
            return dict(cpp=stdout, csv_sha256=sha(dest/"muted.csv"), servo_sha256=sha(dest/"servo.json"),
                        trace_sha256=sha(dest/"trace"))

        first = Path(temp)/"first"
        hashes = branch(first)
        require(branch(Path(temp)/"repeat") == hashes, "Non-reproducible muted branch")
        muted = read_csv(first/"muted.csv")
        require((first/"trace").stat().st_size == len(muted)*TRACE.itemsize, "Wrong trace length")
        alt = np.fromfile(first/"trace", dtype=TRACE)
        require(len(alt) > tick and np.array_equal(frames[:tick], alt[:tick]), "Changed pre-pulse history")
        decisions = alt[::10]
        obs = pack(_history(alt, alt["raw_action"], default), decisions["cmd"], decisions["scan"])
        edges = filter_history(obs[:, 934:], obs[:, 930], decisions["now_us"], decisions["scan_timestamp_us"])
        replayed = predict(session(model), np.column_stack((obs, edges)))
        check_intervention(key, replacement, replayed, decisions["raw_action"], tick//10)
        hip = 0 if side == "left" else 6
        intended = np.zeros(29)
        intended[[hip, hip+4]] = [-rad, rad]
        diff = frames["q_des"][tick]-alt["q_des"][tick]
        require(np.max(np.abs(diff-intended)) < 1.e-6, "Pulse affected other targets")
        return dict(result, tick=tick, foot=side, withdrawn_rad=rad, reach_rad=float(event["correction_rad"]),
                    request_rad=float(event.get("request_rad", event["correction_rad"])),
                    assist_rad=float(event.get("assist_rad", 0.)), source_trace_sha256=digest,
                    test_graph_sha256=sha(graph), **hashes, **response(actual, muted, tick, side, np.sign(rad)))


def metric(values):
    observed = [v for v in values if v is not None]
    return dict(n=len(observed), median=float(np.median(observed)) if observed else None,
                positive=sum(v > 0 for v in observed))


def summarize(rows):
    require(len({r["withdrawn"] for r in rows}) <= 1, "Mixed interventions")
    result = pulse.summarize(rows)
    complete = [r for r in rows if r["eligible"] and not r["truncated"]]
    result.update(truncated=result["eligible"]-len(complete), early_load=sum(r["early_load"] for r in complete),
                  load_order=dict(Counter(r["load_order"] for r in complete)))
    for key in (*METRICS, "first_load_ms", "muted_load_ms"):
        result["by_time"][key] = metric(r[key] for r in complete)
    return result


def paired(reference, candidate):
    """Within-seed differences of independently selected interventions, candidate minus reference."""
    require(len({r["withdrawn"] for r in reference+candidate}) == 1, "Mixed interventions")
    def index(rows):
        table = {(r["actor"].rsplit("_", 1)[1], r["case"]): r for r in rows}
        require(len(rows) == len(table), "Duplicate arm/seed/case")
        return table

    ref, new = index(reference), index(candidate)
    require(ref.keys() == new.keys(), "Unpaired seed or case")
    trials = []
    for seed, case in sorted(ref):
        a, b = ref[seed, case], new[seed, case]
        require(a["profile"] == b["profile"], "Different link profiles")
        item = dict(seed=seed, case=case, eligible=a["eligible"] and b["eligible"], complete=False)
        trials.append(item)
        if not item["eligible"]:
            continue
        item.update(trigger_shift_ms=2*(b["tick"]-a["tick"]), same_foot=b["foot"] == a["foot"],
                    same_sign=b["withdrawn_rad"]*a["withdrawn_rad"] > 0,
                    magnitude_delta_mrad=1000*(abs(b["withdrawn_rad"])-abs(a["withdrawn_rad"])),
                    complete=not (a["truncated"] or b["truncated"]))
        item["matched_trigger"] = item["same_foot"] and item["same_sign"] and item["trigger_shift_ms"] == 0
        if item["complete"]:
            item["delta"] = {k: b[k]-a[k] for k in METRICS if a[k] is not None and b[k] is not None}

    def changes(rows):
        return {k: metric(r["delta"].get(k) for r in rows) for k in METRICS}

    eligible = [r for r in trials if r["eligible"]]
    complete = [r for r in trials if r["complete"]]
    matched = [r for r in complete if r["matched_trigger"]]
    return dict(n=len(trials), eligible=len(eligible), complete=len(complete), matched_trigger=len(matched),
                different_tick=sum(r["trigger_shift_ms"] != 0 for r in eligible),
                different_foot=sum(not r["same_foot"] for r in eligible),
                different_sign=sum(not r["same_sign"] for r in eligible),
                delta=changes(complete), matched_delta=changes(matched), trials=trials)


def panel(rows):
    actors = {f"{arm}_s{i}" for arm in ARMS for i in (1, 2)}
    cases = {c["case"]: c for c in study.matrix() if c["split"] == "holdout"
             and c["scene"] == "gap" and not c.get("stress")}
    selected = [r for r in rows if r["actor"] in actors and r["case"] in cases]
    keys = {(r["actor"], r["case"]) for r in selected}
    require(len(keys) == len(selected) == len(cases)*len(actors) == 80 and
            all(all(r[k] == v for k, v in cases[r["case"]].items()) for r in selected), "Changed Lead panel")
    return selected


def run(root, build, out, jobs, mode="reach"):
    require(mode in ("reach", "mixed", "assist"), "Unknown pulse mode")
    variants = {arm: "assist" if mode != "reach" and arm in ASSIST_ARMS else "reach"
                for arm in (ASSIST_ARMS if mode == "assist" else ARMS)}
    prefix = "pulse_assist" if mode == "assist" else "pulse"
    folder = root/"eval"
    proof = json.loads((out/"replay.json").read_bytes())
    check(folder/"summary.json", proof["summary_sha256"])
    check(folder/"matrix.json", proof["matrix_sha256"])
    check(out/"targets.csv", proof["targets_sha256"])
    doc = json.loads((folder/"summary.json").read_bytes())
    matrix = json.loads((folder/"matrix.json").read_bytes())
    require(doc["complete"] and doc["matrix_sha256"] == proof["matrix_sha256"], "Incomplete evaluation")
    for name in study.NATIVE:
        check(build/name, matrix["protocol"]["hashes"][name])
    selected = [r for r in panel(doc["episodes"]) if r["actor"].split("_")[0] in variants]
    traces = {(r["actor"], r["case"]): r["trace_sha256"] for r in proof["episodes"]}
    require(len(traces) == len(proof["episodes"]), "Duplicate source trace")
    events = defaultdict(list)
    with (out/"targets.csv").open(encoding="utf-8", newline="") as f:
        for event in csv.DictReader(f):
            events[event["actor"], event["case"]].append(event)

    def one(row):
        key = row["actor"], row["case"]
        withdrawn = variants[row["actor"].split("_")[0]]
        event = select(events[key], withdrawn)
        return probe(root, build, doc["models"], row, event, traces[key], withdrawn)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, selected))
    arms = {arm: [r for r in rows if r["actor"].startswith(arm+"_")] for arm in variants}
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out/(prefix+".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        schema=1, branch_repeats=2, mode=mode, withdrawn=variants, window_ms=WINDOW,
        minimum_rad=dict(reach=pulse.MINIMUM_RAD, assist=ASSIST_MIN),
        source_sha256=sha(Path(__file__)), fusion_pulse_sha256=sha(Path(pulse.__file__)),
        replay_sha256=sha(out/"replay.json"), csv_sha256=sha(out/(prefix+".csv")),
        method="First unloaded absolute reach >=10 mrad or assist >=5 mrad, chosen within each actor and case. "
               "Remove that component for one 20 ms decision. Both retain lift. Assist ablation retains the "
               "unassisted request. Signed ankle displacement is original minus muted along "
               "the requested direction, including all downstream feedback.",
        load="First >=20 N on the chosen foot in each branch. before_load is 2 ms before the earlier event "
             "and missing for a 2 ms event. at_first_load is the earlier event. at_load uses the original "
             "branch time. pre_* requires both branches still unloaded. early_load means within 20 ms.",
        censoring="Common windows shorter than 160 ms stay in the CSV but are excluded from response "
                  "summaries. Missing load times are censored, never imputed. One-sided loads do not "
                  "establish a two-sided timing difference. Peak at the window limit may be censored.",
        pairs="Descriptive candidate-minus-reference changes in signed responses within seed and case. "
              "Each arm chooses its own pulse. Trigger mismatch counts use eligible pairs. Matched deltas "
              "require complete windows and identical tick, foot and sign. States and amplitudes may differ.",
        by_withdrawn={kind: summarize([r for r in rows if r["withdrawn"] == kind])
                      for kind in sorted(set(variants.values()))},
        by_arm={arm: summarize(part) for arm, part in arms.items()},
        by_arm_profile={arm: {p: summarize([r for r in part if r["profile"] == p]) for p in ("clean", "combined")}
                        for arm, part in arms.items()},
        paired={f"{b}_vs_{a}": paired(arms[a], arms[b]) for a, b in combinations(variants, 2)
                if variants[a] == variants[b]})
    write_json(out/(prefix+".json"), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_lead"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-lead"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mixed", action="store_true", help="Reach for Fusion/Plan and assist for Servo/Lead.")
    mode.add_argument("--assist-only", action="store_true", help="Only Servo/Lead. Write pulse_assist.*.")
    args = parser.parse_args()
    selected_mode = "mixed" if args.mixed else "assist" if args.assist_only else "reach"
    result = run(args.root, args.build_dir, args.out, args.jobs, selected_mode)
    for name, group in result["by_arm"].items():
        print(name, result["withdrawn"][name], group["eligible"], group["complete"], group["by_time"]["before_load_mm"])
