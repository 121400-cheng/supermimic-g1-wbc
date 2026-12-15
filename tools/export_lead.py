"""Export causal 999-input heads on the immutable Base graph. No additional C++ state."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import compose, helper, numpy_helper
import torch

from fusion_policy import CONTRACT, filter_history
from lead_policy import ARMS, LeadHead
from tools.eval_lead import SOURCE, SOURCE_SUMMARY
from tools.export_fusion import load_predictor, predict
from tools.export_step import session
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json
from touchdown_policy import TouchdownModel

ROOT = Path("runs/g1_lead")
REVIEW = Path("review/g1-lead")
DATA = Path("runs/g1_step/data")
INDEX = "53f76e54f912425a39a8039b27e175c282f2a5e3e3587955b4a98dabbda34cd2"


def source(seed):
    check(SOURCE/"summary.json", SOURCE_SUMMARY)
    models = json.loads((SOURCE/"summary.json").read_bytes())["models"]
    paths = {}
    for arm in ("base", "fusion"):
        model = models[arm+"_"+seed]
        paths[arm] = SOURCE/model["relative_path"]
        check(paths[arm], model["sha256"])
    return paths


def head(root, review, arm, seed):
    models = source(seed)
    meta = session(models["fusion"]).get_modelmeta().custom_metadata_map
    scale = np.array(meta["action_scale"].split(","), np.float32)
    check(Path("cpp_deploy/include/edge_history.hpp"), meta["fusion_header_sha256"])
    phase = load_predictor((models["fusion"].parent/"phase.pt").read_bytes(), meta["step_phase_sha256"])
    fit, arx = (json.loads((review/(k+".json")).read_bytes()) for k in ("fit", "servo"))
    checkpoint = root/"train"/seed/"touchdown.pt"
    check(checkpoint, fit["models"][seed]["sha256"])
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(data["recipe"]["index_sha256"] == INDEX and data["recipe"]["phase_sha256"] == meta["step_phase_sha256"]
            and data["recipe"] == fit["models"][seed]["recipe"] and data["epoch"] == data["recipe"]["epochs"],
            "Unexpected training provenance")
    touchdown = TouchdownModel()
    touchdown.load_state_dict(data["model"], strict=True)
    policy = LeadHead(phase, touchdown, scale, arm, alpha=arx["alpha"], tau_s=arx["tau_s"],
                      beta=arx["profiles"]["combined"]["beta_40ms"]).eval()
    provenance = dict(arm=arm, seed=seed, base_sha256=sha(models["base"]), fusion_sha256=sha(models["fusion"]),
                      phase_sha256=meta["step_phase_sha256"], touchdown_sha256=sha(checkpoint),
                      servo_sha256=sha(review/"servo.json"), fit_sha256=sha(review/"fit.json"),
                      policy_sha256=sha(Path("lead_policy.py")), predictor_sha256=sha(Path("touchdown_policy.py")),
                      header_sha256=meta["fusion_header_sha256"])
    return policy, provenance


def graph(base, policy, info):
    """Reuse every frozen actor node, then apply the bounded policy head on that same observation."""
    stream = BytesIO()
    torch.onnx.export(policy, (torch.zeros(1, 999), torch.zeros(1, 29)), stream,
                      input_names=["packet", "reference"], output_names=["out"],
                      opset_version=17, dynamo=False)
    extra = compose.add_prefix(onnx.load_model_from_string(stream.getvalue()), "lead/")
    model = onnx.load(base)
    g = model.graph
    require(g.input[0].name == "obs" and g.output[0].name == "actions" and
            g.node[-1].output[0] == "actions" and g.input[0].type.tensor_type.shape.dim[1].dim_value == 997
            and model.opset_import[0].version == 17 and extra.graph.node[-1].op_type == "Where",
            "Unexpected ONNX graph")
    g.input[0].type.tensor_type.shape.dim[1].dim_value = 999
    for node in g.node:
        for i, x in enumerate(node.input):
            if x == "obs":
                node.input[i] = "base_input"
    g.node[-1].output[0] = "reference"
    g.initializer.append(numpy_helper.from_array(np.array([997, 2], dtype=np.int64), name="lead_sizes"))
    g.node.insert(0, helper.make_node("Split", ["obs", "lead_sizes"], ["base_input", "edges"], axis=1))
    for node in extra.graph.node:
        for i, x in enumerate(node.input):
            if x in ("lead/packet", "lead/reference"):
                node.input[i] = "obs" if x == "lead/packet" else "reference"
    extra.graph.node[-1].output[0] = "actions"
    g.node.extend(extra.graph.node)
    g.initializer.extend(extra.graph.initializer)
    props = {m.key: m.value for m in model.metadata_props}
    props.update({"lead_"+k: str(v) for k, v in info.items()})
    props.update(fusion_contract=CONTRACT, fusion_header_sha256=info["header_sha256"],
                 run_path="supermimic_g1_lead_"+info["arm"]+"_"+info["seed"])
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def samples(seed):
    check(DATA/"index.json", INDEX)
    rows = json.loads((DATA/"index.json").read_bytes())["episodes"]
    xs, gaps = [], []
    for r in rows:
        if (r["actor"], r["split"], r["profile"]) != ("default_"+seed, "regression", "combined"):
            continue
        check(DATA/r["file"], r["sha256"])
        with np.load(DATA/r["file"], allow_pickle=False) as d:
            x, t = d["obs"], d["tick"]*2000
        edges = filter_history(x[:, 934:], x[:, 930], t, t)
        selected = np.column_stack((x, edges))[::7]
        xs.append(selected)
        gaps.extend([r["scene"] == "gap"]*len(selected))
    require(len(xs) == 13, "Missing source episode")
    return np.concatenate(xs), np.array(gaps)


@torch.inference_mode()
def export(root, review, dest):
    for seed in ("s1", "s2"):
        paths = source(seed)
        x, gap = samples(seed)
        base = predict(session(paths["base"]), x[:, :997])
        old = predict(session(paths["fusion"]), x)
        tx, ref = torch.from_numpy(x), torch.from_numpy(base)
        frozen = head(root, review, "fusion", seed)[0](tx, ref).numpy()
        np.testing.assert_allclose(frozen, old, atol=1e-4, rtol=0)
        for arm in ARMS:
            name = arm+"_"+seed
            folder = dest/name
            folder.mkdir(parents=True)
            policy, info = head(root, review, arm, seed)
            path = folder/"perceptive.onnx"
            path.write_bytes(graph(paths["base"], policy, info))
            actor = session(path)
            out = predict(actor, x)
            diag = policy.diagnose(tx, ref)
            expected = diag["action"].numpy()
            error = float(np.abs(out-expected).max())
            active = (np.abs(out-base) > 1e-6).any(1)
            modified = (np.abs(out-old) > 1e-5).any(1)
            assisted = int(((diag["reach"]-diag["request"]).abs() > 1e-6).any(1).sum())
            require(error <= 1e-4 and modified.any() and active.any() and np.array_equal(out[~gap], base[~gap])
                    and (assisted > 0) == policy.compensate, "Inactive or inconsistent control branch")
            # Invalid, crossed and implausibly displaced edges must bypass even with an active request.
            for pair in ((-9., -9.), (.8, .7), (2., 2.2)):
                probe = x[active].copy()
                probe[:, -2:] = pair
                require(np.array_equal(predict(actor, probe), base[active]), "Fallback differs from Base")
            info.update(sha256=sha(path), frames=len(x), active=int(active.sum()), assisted=assisted,
                        changed_from_fusion=int(modified.sum()), max_action_error=error,
                        fusion_error=float(np.abs(frozen-old).max()))
            write_json(folder/"manifest.json", info)
            print(name, info["active"], assisted, info["changed_from_fusion"], error, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--review", type=Path, default=REVIEW)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.root.mkdir(exist_ok=True, parents=True)
    dest = args.root/"models"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=args.root) as work:
        stage = Path(work)/"models"
        export(args.root, args.review, stage)
        stage.rename(dest)
