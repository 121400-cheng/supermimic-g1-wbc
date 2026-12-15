"""Localize the sole over-limit Relay replay frame, without changing the frozen screen or models."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from relay_policy import choose
from step_policy import leg_delta
from tools import eval_relay as ev
from tools.check_relay import packets
from tools.export_fusion import predict
from tools.export_horizon import model_path
from tools.export_relay import head
from tools.export_step import session
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json


def inspect_direct(path, x, actual):
    """Expose internal nodes of the pinned direct graph only in memory. Verify its action again."""
    graph = onnx.load(path)
    fields = dict(winner=("ArgMax", 7), cost=("Add_30", 1), lifts=("Mul_81", 1),
                  reaches=("Mul_82", 1), feasible=("And_6", 9), cutoff=("Add_33", 1))
    for node, dtype in fields.values():
        graph.graph.output.append(onnx.helper.make_tensor_value_info(
            "lead//"+node+"_output_0", dtype, None))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    probe = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    action, *values = probe.run(None, {"obs": x})
    require(np.array_equal(action, actual), "Diagnostic outputs changed the ORT action")
    return dict(zip(fields, values))


def selection(d, candidates):
    """Reconstruct the left-foot protected set and the actual float32 near-tie boundary."""
    c, f, h, r = (d[k][0, 0] for k in ("cost", "feasible", "lifts", "reaches"))
    eligible = f & (h >= np.where(f, h, np.float32(0)).max())
    best = c[eligible].min()
    cutoff = best+np.float32(1.e-5)*(np.float32(1)+abs(best))
    if "cutoff" in d:
        require(cutoff == d["cutoff"][0, 0, 0], "Unexpected ONNX tie rule")
    winner = int(d["winner"][0, 0, 0])
    require(winner == np.flatnonzero(eligible & (c <= cutoff))[0], "Incorrect first-in-band winner")
    return dict(winner_left_right=d["winner"].reshape(-1).tolist(), left_min_cost=float(best),
                left_cutoff=float(cutoff), left_eligible=np.flatnonzero(eligible).tolist(),
                left_candidates=[dict(index=k, cost=float(c[k]), eligible=bool(eligible[k]),
                                      cost_minus_cutoff=float(c[k]-cutoff),
                                      margin_ulp=float((c[k]-cutoff)/np.spacing(cutoff)),
                                      lift_rad=float(h[k]), reach_rad=float(r[k])) for k in candidates])


def timing(folder, row, tick):
    path = folder/row["csv"]
    check(path, row["csv_sha256"])
    data = np.genfromtxt(path, delimiter=",", names=True)
    require(len(data) == row["ticks"] and np.allclose(data["t"], .002*np.arange(1, len(data)+1)),
            "Unexpected CSV clock")
    seq = int(data["policy_seq"][tick])
    require(seq == tick//10+1, "Unexpected policy sequence")

    def first(mask):
        matches = np.flatnonzero(mask)
        return int(matches[0]) if len(matches) else None

    applied = first(data["applied_seq"] == seq)
    events = {}
    for event in ("left_wall", "right_wall", "left_pit", "right_pit", "fail_tilt", "fail_height", "fail_drop"):
        k = first(data[event] > 0)
        if k is not None:
            ms = int(round(1000*data["t"][k]))
            events[event] = dict(tick=k, logged_ms=ms, logged_ms_minus_decision_ms=ms-tick*2)
    return dict(policy_seq=seq, decision_ms=2*tick, applied_tick=applied,
                applied_start_ms=None if applied is None else 2*applied,
                first_events=events, passed=row["passed"], fall=row["fall"],
                clock="Zero-based 2 ms ticks. Decisions and actuation start at tick entry. "
                      "CSV contact and termination timestamps are at tick end.")


def discrepancy(action, cpp, scale, default, q_des):
    normalized = action-cpp
    delta = normalized*scale
    q_delta = default+action*scale-q_des
    return dict(max_action_error=float(np.abs(normalized).max()),
                max_scaled_error_rad=float(np.abs(delta).max()),
                max_q_des_error_rad=float(np.abs(q_delta).max()),
                max_q_des_error_deg=float(np.degrees(np.abs(q_delta).max())),
                changed_joints=[dict(index=int(i), action_delta=float(normalized[i]),
                                     scaled_delta_rad=float(delta[i]), q_des_delta_rad=float(q_delta[i]))
                                for i in np.flatnonzero((normalized != 0) | (q_delta != 0))])


@torch.inference_mode()
def run(root, review):
    torch.set_num_threads(1)
    folder = root/"eval"
    replay = ev.read(review/"replay.json")
    check(folder/"summary.json", replay["summary_sha256"])
    check(folder/"matrix.json", replay["matrix_sha256"])
    doc = ev.read(folder/"summary.json")
    protocol = ev.read(folder/"matrix.json")["protocol"]
    require(doc["complete"] and doc["matrix_sha256"] == replay["matrix_sha256"]
            and protocol["screen"] == ev.SCREEN, "Changed campaign or screen")
    limit = protocol["screen"]["max_action_error"]
    flagged = [(r, t) for r in replay["episodes"] for t in r["divergent_ticks"]]
    require(len(flagged) == replay["overall"]["cross_runtime_frames"] == 1, "Expected one flagged decision")
    (flag, tick), = flagged
    name, case = flag["actor"], flag["case"]
    row, = [r for r in doc["episodes"] if r["actor"] == name and r["case"] == case]
    require(row["trace_sha256"] == flag["trace_sha256"] and tick % 10 == 0, "Unexpected trace or tick")
    seed = name.split("_")[-1]
    models = root/"models"/name
    check(models/"manifest.json", doc["models"][name]["manifest_sha256"])
    manifest = ev.read(models/"manifest.json")
    policy, info = head("relay", seed, review)
    require(all(manifest[k] == v for k, v in info.items())
            and doc["models"][name]["sha256"] == manifest["sha256"], "Relay provenance mismatch")
    check(models/"direct.onnx", manifest["direct_sha256"])
    check(models/"perceptive.onnx", manifest["sha256"])
    x, actual, target, default, scale = packets(root, row)
    ref = predict(session(model_path("base_"+seed)), x[:, :997])
    native = predict(session(models/"perceptive.onnx"), x)
    require(np.array_equal(native, actual), "C++ and exported policy differ")
    require(np.max(np.abs(default+actual*scale-target)) < 1.e-6, "Unmatched C++ setpoint")
    i = tick//10
    frame = slice(i, i+1)
    require(np.array_equal(predict(session(models/"direct.onnx"), x[frame]), actual[frame]),
            "Direct and conditional policies differ at the flagged frame")
    tx, base = torch.from_numpy(x), torch.from_numpy(ref)
    batch = policy.diagnose(tx, base)
    single = policy.diagnose(tx[frame], base[frame])
    require(single["valid"].all() and batch["valid"][i].all(), "Bypass frame")
    errors = np.abs(batch["action"].numpy()-actual).max(1)
    require((np.flatnonzero(errors > limit)*10).tolist() == [tick]
            and float(errors[i]) == flag["max_actor_error"], "Original batch mismatch did not reproduce")
    plain = inspect_direct(models/"direct.onnx", x[frame], actual[frame])
    variants = dict(torch_batch={k: v[frame].numpy() for k, v in batch.items()},
                    torch_single={k: v.numpy() for k, v in single.items()}, ort_direct=plain)
    require(all(np.array_equal(d["feasible"], plain["feasible"]) for d in variants.values()),
            "Feasibility changed")
    require(np.array_equal(variants["torch_single"]["winner"], plain["winner"])
            and batch["winner"][i, 0] != single["winner"][0, 0]
            and batch["winner"][i, 1] == single["winner"][0, 1], "Unexpected selection pattern")
    candidates = sorted({int(d["winner"][0, 0, 0]) for d in variants.values()})
    choices = {k: selection(d, candidates) for k, d in variants.items()}
    require(all(v["left_eligible"] == choices["ort_direct"]["left_eligible"] for v in choices.values()),
            "Lift protection changed")
    # Substitute just the costs, then just the indices. Never feed either result back into the trace.
    swapped = choose(torch.from_numpy(plain["cost"]), batch["feasible"][frame], batch["lifts"][frame], True)
    require(np.array_equal(swapped.numpy(), plain["winner"]), "Costs alone do not explain selection")
    h, r = (batch[k][frame].gather(2, swapped).squeeze(-1) for k in ("lifts", "reaches"))
    fixed = base[frame]+leg_delta(h, r)/policy.source.lead.scale
    diffs = {k: discrepancy(action, actual[i], scale, default, target[i]) for k, action in
             (("torch_batch", batch["action"][i].numpy()), ("torch_single", single["action"][0].numpy()),
              ("torch_batch_with_ort_winner", fixed[0].numpy()), ("ort", native[i]))}
    require(diffs["torch_batch_with_ort_winner"]["max_action_error"] <= limit,
            "Material discrepancy remains after controlling basis choice")
    joint_names = dict(line.split("=", 1) for line in (folder/name/"meta.txt").read_text().splitlines()
                       if "=" in line)["joint_names"].split(",")
    for diff in diffs.values():
        for joint in diff["changed_joints"]:
            joint["name"] = joint_names[joint["index"]]
    result = dict(actor=name, case=case, tick=tick, episode_frames=len(x), replay_frames=replay["overall"]["frames"],
                  replay_sha256=sha(review/"replay.json"), summary_sha256=replay["summary_sha256"],
                  matrix_sha256=replay["matrix_sha256"], trace_sha256=row["trace_sha256"],
                  csv_sha256=row["csv_sha256"], model_sha256=manifest["sha256"],
                  direct_sha256=manifest["direct_sha256"], torch=torch.__version__, ort=ort.__version__,
                  cpu_threads=1, action_limit=limit, original_batch_pass=False,
                  episode_ort_cpp_exact=True, frame_direct_and_probe_exact=True,
                  selection=choices, feasible_masks_identical=True, ort_costs_alone_flip_batch_winner=True,
                  differences_vs_cpp=diffs, timing=timing(folder, row, tick),
                  scope="One frozen simulation trajectory. The batch is the entire episode. Single-frame "
                        "PyTorch and the instrumented direct ONNX graph use only the flagged packet. "
                        "C++ logged actions, not plan indices. Candidate IDs are zero-based. "
                        "Float32 cost differences cross the protected near-tie cutoff. Negative margin "
                        "means inside. Joint differences are requested targets, not measured motion. "
                        "No counterfactual rollout, hardware claim or change to the failed replay screen.")
    write_json(review/"divergence.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ev.ROOT)
    parser.add_argument("--review", type=Path, default=ev.REVIEW)
    args = parser.parse_args()
    report = run(args.root, args.review)
    print(report["actor"], report["case"], report["tick"], report["differences_vs_cpp"])
