"""Offline numerical sensitivity of the frozen FootMPC candidate tables. No SIL rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.servo_stress import require
from tools.step_data import check, sha

WIDTH = 1.e-4  # Absolute candidate cost, independent of the normalized action reporting threshold.
ACTION_TOL = 1.e-4
ULPS = (1, 32)
REVIEW = Path("review/g1-horizon")


def weights(cost, feasible, width=WIDTH):
    """Reject infeasible choices before the minimum. Accumulate offline in float64."""
    cost = np.asarray(cost, np.float64)
    feasible = np.asarray(feasible)
    require(cost.ndim == 2 and cost.size and cost.shape == feasible.shape and feasible.dtype == bool
            and np.isfinite(cost).all() and feasible.any(1).all(), "Invalid candidate table")
    require(np.isfinite(width) and width > 0, "Invalid cost window")
    allowed = np.where(feasible, cost, np.inf)
    winner = allowed.argmin(1)
    gap = allowed - allowed.min(1, keepdims=True)
    raw = np.maximum(width - gap, 0.)
    w = raw / raw.sum(1, keepdims=True)
    regret = (w * np.where(feasible, gap, 0.)).sum(1)
    require((regret <= width).all() and not w[~feasible].any(), "Invalid weighted candidate cost")
    return winner, w, regret


def pitch(lift, reach):
    return np.stack((-.5*lift-reach, lift, -.5*lift+reach), axis=-1)


def select(cost, feasible, plans, previous):
    """Use one weight vector per foot for the entire eight-step sequence."""
    from horizon_policy import MAX_INNER, MAX_SLEW

    require(plans.shape == (*cost.shape, 8, 3) and previous.shape == (len(cost), 3)
            and np.isfinite(plans).all() and np.isfinite(previous).all(), "Invalid pitch plans")
    best, w, regret = weights(cost, feasible)
    hard = plans[np.arange(len(cost)), best, 0]
    soft = np.einsum("nk,nktj->ntj", w, plans)
    limit = np.maximum(MAX_SLEW, abs(previous))
    excess = abs(previous+soft[:, 0])-limit
    inner = abs(np.diff(soft, axis=1)).max()
    require(excess.max() <= 1.e-6 and inner <= MAX_INNER + 1.e-6 and not soft[:, -1].any(),
            "Blended trajectory violates pitch bounds")
    info = dict(feet=len(best), multi_candidate_feet=int(((w > 0).sum(1) > 1).sum()),
                rejected_candidates=int((~feasible).sum()), max_weighted_cost_gap=float(regret.max()),
                mean_weighted_cost_gap=float(regret.mean()), max_first_excess_rad=float(excess.max(initial=0.)),
                max_inner_slew_rad=float(inner))
    return dict(choice=best, hard=hard, blend=soft[:, 0], info=info)


def perturb(cost, plans, hard, steps):
    """Directed float32 stress favors candidates whose first pitch command differs."""
    require(cost.dtype == np.float32 and steps > 0, "Expected float32 costs and positive ULP steps")
    same = abs(plans[:, :, 0]-hard[:, None]).max(-1) <= 1.e-7
    toward = np.where(same, np.float32(np.inf), np.float32(-np.inf))
    out = cost
    for _ in range(steps):
        out = np.nextafter(out, toward)
    return out


def error(left, right, scale):
    delta = abs(left.astype(np.float64)-right)
    normalized = (delta/scale).max(1)
    return dict(max_rad=float(delta.max()), mean_peak_rad=float(delta.max(1).mean()),
                max_normalized_action=float(normalized.max()),
                feet_over_action_tol=int((normalized > ACTION_TOL).sum()))


def compare(left, right, scale):
    return dict(discrete_choice_changes=int((left["choice"] != right["choice"]).sum()),
                hard=error(left["hard"], right["hard"], scale),
                blend=error(left["blend"], right["blend"], scale))


def synthetic(controller):
    """A one-ULP tie between two feasible sequences, plus an infeasible cheaper distractor."""
    plans = pitch(.080*controller.lift_basis.numpy(), .060*controller.reach_basis.numpy())[None]
    prev = np.array([[-.03, .01, 0.]], np.float32)
    feasible = (abs(prev[:, None]+plans[:, :, 0]) <= .10).all(-1)
    costs = np.full((1, 49), 2., np.float32)
    costs[0, [0, 21, 24]] = [1., np.nextafter(np.float32(1.), np.float32(2.)), 0.]
    require(feasible[0, 0] and feasible[0, 21] and not feasible[0, 24], "Unexpected candidate order")
    a = select(costs, feasible, plans, prev)
    b = select(perturb(costs, plans, a["hard"], 1), feasible, plans, prev)
    return dict(original=int(a["choice"][0]), perturbed=int(b["choice"][0]), infeasible=24,
                hard_max_rad=float(abs(a["hard"]-b["hard"]).max()),
                blend_max_rad=float(abs(a["blend"]-b["blend"]).max()),
                max_weighted_cost_gap=max(z["info"]["max_weighted_cost_gap"] for z in (a, b)))


def probe(path):
    """Expose existing tensors in a memory-only ONNX copy. Never replace a node or save a graph."""
    import onnx
    import onnxruntime as ort

    model = onnx.load(path)
    nodes = model.graph.node
    producers = {y: node for node in nodes for y in node.output}
    argmin, = (node for node in nodes if node.op_type == "ArgMin")
    mask = producers[argmin.input[0]]
    require(mask.op_type == "Where", "Missing feasibility guard")
    paths = {}
    for node in nodes:
        if node.op_type == "GatherElements" and node.input[1] == argmin.output[0]:
            gather = producers[node.input[0]]
            mul = producers[gather.input[0]]
            require(gather.op_type == "Gather" and mul.op_type == "Mul", "Unexpected candidate extraction")
            paths[mul.input[1].split(".")[-1]] = mul.output[0]
    types = onnx.TensorProto
    for name, kind, tail in ((mask.input[1], types.FLOAT, [49]), (mask.input[0], types.BOOL, [49]),
                             (argmin.output[0], types.INT64, [1]),
                             (paths["lift_basis"], types.FLOAT, [49, 8]),
                             (paths["reach_basis"], types.FLOAT, [49, 8])):
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, kind, [1, 2, *tail]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def packets(data, seed):
    from fusion_policy import UNAVAILABLE, filter_history
    from tools.export_lead import INDEX

    check(data/"index.json", INDEX)
    rows = json.loads((data/"index.json").read_bytes())["episodes"]
    trials, xs, ids = [], [], []
    for r in rows:
        if (r["actor"], r["split"], r["scene"]) != ("default_"+seed, "regression", "gap"):
            continue
        if r["profile"] not in ("clean", "combined"):
            continue
        check(data/r["file"], r["sha256"])
        with np.load(data/r["file"], allow_pickle=False) as sample:
            obs, tick = sample["obs"], sample["tick"]
        require(len(obs) == r["frames"] and np.array_equal(tick, 10*np.arange(1, len(obs)+1)), "Clock drift")
        edges = filter_history(obs[:, 934:], obs[:, 930], tick*2000, tick*2000)
        visible = edges[:, 0] != UNAVAILABLE
        xs.append(np.column_stack((obs[visible], edges[visible])))
        ids.extend((r["case"], int(t)) for t in tick[visible])
        trials.append(dict(case=r["case"], sha256=r["sha256"], frames=len(obs), visible=int(visible.sum())))
    require(len({r["case"] for r in trials}) == len(trials) == 16, "Expected sixteen historical gap logs")
    return np.concatenate(xs), ids, trials


def study(model, x, base, ids, path):
    import torch
    from horizon_policy import PITCH
    from tools.export_fusion import predict
    from tools.export_step import session

    controller = model.mpc
    with torch.inference_mode():
        d = {k: v.numpy() for k, v in model.diagnose(torch.from_numpy(x), torch.from_numpy(base)).items()}
    original = predict(session(path), x)
    ort = probe(path)
    observed = [ort.run(None, {"obs": row[None]}) for row in x]
    action, cost, mask, choice, lift, reach = [np.concatenate(a) for a in zip(*observed, strict=True)]
    require(np.array_equal(original, action), "Observing intermediate outputs changed ONNX actions")
    # Study legs where at least one runtime proposes a nonzero correction, including candidates it rejects.
    active = ((abs(d["nominal_lift"])+abs(d["nominal_reach"]) > 0)
              | ((abs(lift)+abs(reach)).max((2, 3)) > 0))
    require(active.any(), "No active legs")
    i, leg = np.nonzero(active)
    c, f = d["cost"][active], d["feasible"][active]
    prev = d["previous_step"][active]
    scale = model.lead.scale.numpy()[PITCH].reshape(2, 3)[leg]
    plans = pitch(d["nominal_lift"][active, None, None]*controller.lift_basis.numpy(),
                  d["nominal_reach"][active, None, None]*controller.reach_basis.numpy())
    a = select(c, f, plans, prev)
    b = select(cost[active], mask[active], pitch(lift[active], reach[active]), prev)
    require(np.array_equal(a["choice"], d["choice"][active]) and np.array_equal(b["choice"], choice[active, 0]),
            "Discrete winner mismatch")
    for ref, actual in ((a, d["action"]), (b, original)):
        measured = (actual-base)[:, PITCH].reshape(-1, 2, 3)[active]*scale
        require(abs(measured-ref["hard"]).max() <= 1.e-6, "First correction mismatch")
    runtime = compare(a, b, scale)
    runtime.update(probe_exact=True, max_cost_delta=float(abs(c-cost[active]).max()),
                   max_original_action_delta=float(abs(original-d["action"]).max()),
                   differing_masks=int((mask[active] != f).any(1).sum()))
    ref = error(a["hard"], a["blend"], scale)
    stress = {}
    for n in ULPS:
        noisy = perturb(c, plans, a["hard"], n)
        other = select(noisy, f, plans, prev)
        stress[str(n)] = compare(a, other, scale)
        stress[str(n)]["max_cost_delta"] = float(abs(noisy-c).max())
    k = int(abs(a["hard"]-b["hard"]).max(1).argmax())
    case, tick = ids[i[k]]
    runtime["largest_first_difference"] = dict(case=case, tick=tick, leg=int(leg[k]),
        torch_choice=int(a["choice"][k]), ort_choice=int(b["choice"][k]),
        hard_rad=float(abs(a["hard"][k]-b["hard"][k]).max()),
        blend_rad=float(abs(a["blend"][k]-b["blend"][k]).max()))
    return dict(onnx_sha256=sha(path), packets=len(x), torch=a["info"], ort=b["info"],
                torch_blend_vs_original=ref, cross_runtime=runtime, directed_float32_ulps=stress)


def run():
    import torch
    import onnxruntime as ort
    from tools import export_horizon as ex
    from horizon_policy import MAX_INNER, MAX_SLEW

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pulse = ex.read(REVIEW/"impulse.json")
    require(len(pulse["episodes"]) == 20, "Unexpected pulse panel")
    result = dict(schema=1, scope="Offline historical candidate sensitivity only. No Horizon evaluation inputs, "
                  "new simulation, controller changes, deployment or acceptance decision.",
                  protocol=dict(cost_window=WIDTH, action_tol=ACTION_TOL, max_first_rad=MAX_SLEW,
                    first_rule="Each component bounded by max(0.1 rad, absolute uncorrected target step).",
                    max_inner_correction_rad=MAX_INNER,
                    selection="All visible archived Step default gap regression frames, clean and combined. "
                              "Per-foot statistics require nonzero nominal correction from either runtime.",
                    comparison="Batched CPU PyTorch and single-packet CPU ORT with the same Base output. "
                               "Hard and blended comparisons use first pitch corrections before output rounding.",
                    stress="Raise float32 cost of every first command within 1e-7 rad of the original winner "
                           "and lower others by the indicated nextafter steps. Feasibility stays fixed.",
                    bound="Reject infeasible candidates then normalize max(0, window - (cost - best)). "
                          "A common convex combination over the eight steps preserves first and internal "
                          "pitch bounds. Weighted candidate cost minus best is at most the window. This "
                          "does not bound recomputed trajectory cost, action drift or closed-loop performance. "
                          "Weights use float64 offline. A changing feasibility mask can still cause jumps."),
                  versions=dict(torch=str(torch.__version__), onnxruntime=ort.__version__, numpy=np.__version__),
                  script_sha256=sha(Path(__file__)), impulse_sha256=sha(REVIEW/"impulse.json"),
                  step_index_sha256=ex.prior.INDEX, historical_pulses=len(pulse["episodes"]),
                  kernel_fit_counts={k: v["training"] for k, v in pulse["validation"].items()},
                  histories={}, actors={})
    for seed in ("s1", "s2"):
        x, ids, result["histories"][seed] = packets(ex.prior.DATA, seed)
        base = ex.predict(ex.session(ex.model_path("base_"+seed)), x[:, :997])
        for arm in ("mpc", "horizon"):
            actor = arm+"_"+seed
            model, lineage = ex.head(ex.ROOT, REVIEW, arm, seed)
            folder = ex.ROOT/"models"/actor
            manifest = ex.read(folder/"manifest.json")
            require(all(manifest[k] == v for k, v in lineage.items()), "Changed actor lineage")
            path = folder/"perceptive.onnx"
            check(path, manifest["sha256"])
            if "synthetic" not in result:
                result["synthetic"] = synthetic(model.mpc)
            result["actors"][actor] = study(model, x, base, ids, path)
            check(path, manifest["sha256"])
            print(actor, result["actors"][actor]["cross_runtime"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REVIEW/"precision.json")
    args = parser.parse_args()
    from tools.train_step import write_json
    write_json(args.out, run())
