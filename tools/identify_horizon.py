"""Identify short, closed-loop ankle response kernels with single-decision interventions on old routes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import eval_lead, fusion_pulse
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json

SOURCE = "5213300a9a977ffda2436481075e44451614cae3a0f0186960dcaf2fd8105f32"
DOSE = .024
STEPS = 8
FIT = {202, 221, 239}


def select(d, bank):
    """Use offline telemetry only to choose one collision-free swing window before the first crossing."""
    t = np.arange(200, len(d)-10*STEPS+1, 10)
    require(len(t) > 0, "Short source")
    hit = np.maximum.reduce([d[k] for k in ("left_wall", "right_wall", "left_pit", "right_pit")])
    clear = (np.cumsum(hit)[t+10*STEPS-1] == 0) & (d["x"][t-1] < bank)
    idx = t[:, None]+np.arange(-1, STEPS*10)
    choices = []
    for leg in ("left", "right"):
        eligible = clear & (d[leg+"_support_fz"][idx] < 20).all(axis=1)
        choices.extend((abs(float(d["x"][k-1])-bank+.34), int(k), leg) for k in t[eligible])
    require(choices, "No intact swing")
    return min(choices)[1:]


def perturb(action, scale, leg, axis):
    hip = {"left": 0, "right": 6}[leg]
    requested = np.zeros(29, np.float32)
    requested[[hip, hip+3, hip+4]] = np.array({"reach": [-1, 0, 1], "lift": [-.5, 1, -.5]}[axis])*DOSE
    return action+requested/scale, requested


def run_one(root, build, doc, scenes, traces, row):
    from cpp_deploy.run_sil import TRACE
    from fusion_policy import filter_history
    from tools.check_stride import capture
    from tools.export_fusion import predict
    from tools.export_step import session
    from tools.lead_pulse import check_intervention
    from tools.verify_actor_traces import _history

    name = row["actor"]
    folder = root/"eval"
    info = doc["models"][name]
    model = folder/info["relative_path"]
    frames, default, scale, digest = capture(root, build, info, row)
    require(digest == traces[name, row["case"]], "Changed source trace")
    orig = read_csv(folder/row["csv"])
    bank = scenes[row["course"]]["gaps_m"][0][0]
    tick, leg = select(orig, bank)
    action = frames["raw_action"][tick].copy()
    sess = session(model)
    output = dict(actor=name, case=row["case"], profile=row["profile"], fit=row["width_mm"] in FIT,
                  trace_sha256=digest, foot=leg, tick=tick)
    for axis in ("reach", "lift"):
        modified, delta = perturb(action, scale, leg, axis)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            graph = dest/"temporary.onnx"
            fusion_pulse.ablation(model, action, modified, graph)

            def branch(path):
                path.mkdir()
                trial = dict(row, duration_s=(tick+STEPS*10)*.002, flags=[*row["flags"], "--trace", str(path/"trace")])
                stdout = eval_lead.stride.old.simulate(build, folder, graph, folder/name/"meta.txt",
                                                       trial, path/"pulse.csv", path/"servo.json")
                return dict(cpp=stdout, csv_sha256=sha(path/"pulse.csv"), trace_sha256=sha(path/"trace"),
                            servo_sha256=sha(path/"servo.json"))
            path = dest/"first"
            log = branch(path)
            require(branch(dest/"second") == log, "Non-repeatable pulse")
            alt = np.fromfile(path/"trace", dtype=TRACE)
            d = read_csv(path/"pulse.csv")
            require(len(d) == len(alt) == tick+STEPS*10 and np.array_equal(frames[:tick], alt[:tick])
                    and np.array_equal(d[:tick], orig[:tick]), "Unmatched prehistory")
            dec = alt[::10]
            x = pack(_history(alt, alt["raw_action"], default), dec["cmd"], dec["scan"])
            edges = filter_history(x[:, 934:], x[:, 930], dec["now_us"], dec["scan_timestamp_us"])
            check_intervention(action, modified, predict(sess, np.column_stack((x, edges))),
                               dec["raw_action"], tick//10)
            require(np.abs(alt["q_des"][tick]-frames["q_des"][tick]-delta).max() < 1.e-6, "Wrong dose")
            t = tick+np.arange(1, STEPS+1)*10-1
            points = np.stack([(d[leg+k][t]-orig[leg+k][t])/DOSE for k in ("_ankle_x", "_sole_z")], axis=1)
            impact = (d[leg+"_support_fz"][tick:] >= 20) | (d[leg+"_wall"][tick:] > 0) | (d[leg+"_pit"][tick:] > 0)
            output[axis] = dict(response_m_per_rad=points.tolist(), contact=bool(impact.any()), **log)
    return output


def fit(events):
    kernels, validation = {}, {}
    for axis in ("reach", "lift"):
        samples = [r for r in events if r["fit"] and not r[axis]["contact"]]
        held = [r for r in events if not r["fit"]]
        require(len(samples) >= 8 and len(held) == 8, "Insufficient swing coverage")
        kernel = np.median([r[axis]["response_m_per_rad"] for r in samples], axis=0)
        kernels[axis] = kernel.tolist()
        x = np.asarray([r[axis]["response_m_per_rad"] for r in held])
        validation[axis] = dict(training=len(samples), held=len(held), contacts=sum(r[axis]["contact"] for r in held),
                                zero_mae_mm=(np.abs(x).mean((0, 1))*DOSE*1000).tolist(),
                                model_mae_mm=(np.abs(x-kernel).mean((0, 1))*DOSE*1000).tolist())
    return kernels, validation


def run(root, build, out, jobs):
    folder = root/"eval"
    check(folder/"summary.json", SOURCE)
    doc = json.loads((folder/"summary.json").read_bytes())
    check(folder/"matrix.json", doc["matrix_sha256"])
    matrix = json.loads((folder/"matrix.json").read_bytes())
    for k in eval_lead.NATIVE:
        check(build/k, matrix["protocol"]["hashes"][k])
    reference = json.loads(Path("review/g1-lead/replay.json").read_bytes())
    require(reference["summary_sha256"] == SOURCE, "Unverified reference")
    traces = {(r["actor"], r["case"]): r["trace_sha256"] for r in reference["episodes"]}
    panel = [r for r in doc["episodes"] if r["actor"].startswith("lead_") and r["split"] == "holdout"
             and r["scene"] == "gap" and not r.get("stress")]
    require(len(panel) == 20, "Incomplete pulse panel")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(lambda r: run_one(root, build, doc, matrix["scenes"], traces, r), panel))
    kernel, accuracy = fit(rows)
    report = dict(summary_sha256=SOURCE, source_sha256=sha(Path(__file__)), dose_rad=DOSE, step_ms=20,
                  steps=STEPS, repeats=2, output_axes=["ankle_x", "sole_z"], kernel=kernel,
                  validation=accuracy, episodes=rows)
    write_json(out, report)
    print(json.dumps({k: report[k] for k in ("kernel", "validation")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_lead"))
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--out", type=Path, default=Path("review/g1-horizon/impulse.json"))
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    run(args.root, args.build_dir, args.out, args.jobs)
