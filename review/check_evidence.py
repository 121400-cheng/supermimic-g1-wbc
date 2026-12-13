"""Read-only SuperMimic evidence checks. No simulator or training imports.

python review/check_evidence.py             # archived metrics, stdlib only
python review/check_evidence.py --onnx      # also inspect packages and probe the gate
python review/check_evidence.py --check     # same, exit 1 on CSV or flat-policy mismatch
"""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def report(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def records():
    files = [p for p in RESULTS.rglob("*") if p.is_file()]
    print("Local results:", dict(sorted(Counter(p.suffix for p in files).items())))
    missing = set()
    for p in sorted(RESULTS.rglob("*.json")):
        data = report(p)
        for field in ("onnx_file", "showcase_gif"):
            if field in data and not (ROOT / data[field]).is_file():
                missing.add(data[field])
    print("Missing ONNX/GIF references:", sorted(missing))
    with (RESULTS / "prediction.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for segment in ("Straight", "Turning"):
        for step in (1, 8, 32):
            errors = [float(r["body_error_cm"]) for r in rows
                      if r["segment"] == segment and int(r["step"]) == step]
            print(f"{segment:8} H={step:2} n={len(errors)} body cm "
                  f"mean={stats.mean(errors):.5f} max={max(errors):.5f}")

    diff, count = [], 0
    for p in sorted(RESULTS.glob("velocity-*/velocity.csv")):
        meta = report(p.with_suffix(".json"))
        groups = defaultdict(list)
        with p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                groups[row["case"]].append({k: float(v) for k, v in row.items() if k != "case"})
                count += 1
        if set(groups) != set(meta):
            raise ValueError(f"Case mismatch for {p}")
        for case, data in groups.items():
            if meta[case]["status"] != "completed":
                print(p.parent.name, case, meta[case]["status"])
                continue
            tail = [r for r in data if r["time_s"] > 4]
            if len(tail) != 50:
                raise ValueError(f"Expected 50 final samples for {p}: {case}")
            metrics = {}
            for axis in ("vx", "vy", "wz"):
                metrics[axis + "_last_second_mean"] = stats.mean(r[axis] for r in tail)
                metrics[axis + "_last_second_mae"] = stats.mean(
                    abs(r[axis] - r[axis + "_cmd"]) for r in tail)
            diff.extend(abs(v - meta[case][k]) for k, v in metrics.items())
            axis = {"left": "vy", "turn": "wz"}.get(case, "vx")
            extra = ""
            if case == "forward_then_stop":
                pre = stats.mean(r["vx"] for r in data if 1.5 < r["time_s"] <= 2.5)
                extra = f"  pre-stop vx={pre:.6f}"
            print(f"{p.parent.name:17} {case:17} {axis}  "
                  f"mean={metrics[axis + '_last_second_mean']:+.6f}  "
                  f"MAE={metrics[axis + '_last_second_mae']:.6f}{extra}")
    print(f"Velocity: {count} rows, {len(diff)} metrics, max |CSV-JSON|={max(diff):.3g}")

    skills = report("five-skills-eval.json")
    skills["loco4d"] = report("loco4d/loco4d_report.json")["five_skill_preservation"]
    skills["flagship"] = report("unified_flagship/unified_flagship_report.json")["five_skills_preservation"]
    for stage, clips in skills.items():
        if set(clips) != set(skills["base_5skill"]):
            raise ValueError(f"Clip names differ at {stage}")
        err = stats.mean(c["mean_body_error_cm"] for c in clips.values())
        ret = stats.mean(c["normalized_return"] for c in clips.values())
        fails = sum(c["failed"] for c in clips.values())
        print(f"{stage:17} {err:.4f} cm, return={ret:.5f}, failed={fails}/{len(clips)}")

    polar = report("rma_sysid/rma_sysid_push_report.json")["polar_push_recovery_100ms"]
    a, b = polar["unified_flagship"], polar["base_joint_cotrain"]
    if a["angles_deg"] != b["angles_deg"]:
        raise ValueError("Push directions are not aligned")
    u, v = a["max_survivable_N"], b["max_survivable_N"]
    d = [x - y for x, y in zip(u, v, strict=True)]
    print("100 ms pushes: mean N", stats.mean(u), stats.mean(v),
          "W/T/L", sum(x > 0 for x in d), d.count(0), sum(x < 0 for x in d),
          "at sweep ceiling", u.count(620), v.count(620))
    print(f"Independent 2% drops: P(any of 63)={1 - 0.98**63:.6f}")
    print(f"Zero plane + independent 15 mm Gaussian noise and drops: "
          f"P(gate > 0)={1 - (0.98 * math.erf(2 / math.sqrt(2)))**63:.6f}")
    return all(math.isfinite(x) and x < 1e-10 for x in diff)


def policies():
    import numpy as np
    import onnx
    import onnxruntime as ort

    print("Versions: numpy", np.__version__, "onnx", onnx.__version__, "ort", ort.__version__)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1

    def session(graph):
        onnx.checker.check_model(graph)
        return ort.InferenceSession(graph.SerializeToString(), options,
                                    providers=["CPUExecutionProvider"])

    def infer(model, x):
        y = model.run(["actions"], {"obs": x})[0]
        if y.shape != (1, 29) or not np.isfinite(y).all():
            raise ValueError("Expected 29 finite actions")
        return y

    def upright(n):
        x = np.zeros((1, n), np.float32)
        x[0, 2:30:3] = -1
        x[0, 930:933] = [0.8, 0, 0]
        if n > 933:
            x[0, 933] = 0.73
        return x

    pair = {}
    for p in sorted((RESULTS / "onnx").glob("*.onnx")):
        graph = onnx.load(p)
        model = session(graph)
        meta = model.get_modelmeta().custom_metadata_map
        names = [s.strip() for s in meta["joint_names"].split(",")]
        if len(names) != 29 or len(set(names)) != 29 or not all(names):
            raise ValueError(f"Invalid joint list in {p.name}")
        for key in ("action_scale", "default_joint_pos", "joint_stiffness", "joint_damping"):
            arr = np.array(meta[key].split(","), dtype=float)
            if arr.shape != (29,) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {key} in {p.name}")
        n = model.get_inputs()[0].shape[1]
        infer(model, upright(n))
        print(p.name, n, "-> 29 finite, sha256", hashlib.sha256(p.read_bytes()).hexdigest())
        if p.stem in ("policy_perceptive_g1", "policy_unified_flagship_g1"):
            pair[n] = model, graph

    blind, base = pair[934]
    perc, graph = pair[997]
    init_a, init_b = [
        {item.name: onnx.numpy_helper.to_array(item) for item in g.graph.initializer}
        for g in (base, graph)
    ]
    shared = init_a.keys() & init_b.keys()
    print("Identical shared initializers:",
          sum(np.array_equal(init_a[k], init_b[k]) for k in shared), "/", len(shared))
    print("Adapter parameters:",
          sum(v.size for k, v in init_b.items() if k.startswith(("scan_trunk.", "delta_"))))
    # Probe all 63 isolated dropouts against the identical zero-scan input.
    x = upright(997)
    y = infer(perc, x)
    drops = []
    for col in range(934, 997):
        z = x.copy()
        z[0, col] = -0.60
        drops.append(float(np.max(np.abs(infer(perc, z) - y))))
    print(f"Single missing ray vs zero scan, max |delta action| range {min(drops):.6f}..{max(drops):.6f}")

    # Synthetic histories test a function identity, not robot performance.
    rng = np.random.default_rng(42)
    inputs = [x]
    for _ in range(64):
        z = x.copy()
        z[0, :930] += rng.uniform(-0.025, 0.025, 930).astype(np.float32)
        z[0, 930:934] = rng.uniform([0, -0.2, -0.3, 0.5], [1, 0.2, 0.3, 0.76])
        inputs.append(z)
    refs = [infer(blind, z[:, :934]) for z in inputs]

    def compare(candidate, label):
        errors = [float(np.max(np.abs(infer(candidate, z) - ref)))
                  for z, ref in zip(inputs, refs, strict=True)]
        print(f"{label}, zero scan n={len(errors)}, max |delta action| "
              f"upright={errors[0]:.8f} median={stats.median(errors):.8f} "
              f"worst={max(errors):.8f}, >1e-5: {sum(e > 1e-5 for e in errors)}")
        return max(errors) <= 1e-5

    ok = compare(perc, "Archived")
    # Diagnostic for this export only. Never write the edited graph to disk.
    for i, node in enumerate(graph.graph.node):
        if node.op_type != "Gemm" or "loco4d_encoder.9.weight" not in node.input:
            continue
        name = node.output[0]
        consumers = [n.op_type for n in graph.graph.node if name in n.input]
        if consumers == ["Add"]:
            node.output[0] = name + "_review_pre_tanh"
            op = onnx.helper.make_node("Tanh", [node.output[0]], [name])
            graph.graph.node.insert(i + 1, op)
            compare(session(graph), "In-memory Tanh probe")
        break
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", action="store_true", help="run CPU model diagnostics")
    parser.add_argument("--check", action="store_true", help="also fail on velocity or zero-scan mismatch")
    args = parser.parse_args()
    csv_ok = records()
    if args.onnx or args.check:
        parity_ok = policies()
        if args.check and not (csv_ok and parity_ok):
            raise SystemExit(1)
