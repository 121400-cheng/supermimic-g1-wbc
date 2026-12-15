"""Bind two external edge coordinates to the frozen, SHA-pinned G1 Step v1 graph."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch

from fusion_policy import CONTRACT, corrections, filter_history, measure
from step_policy import PhaseModel
from tools.export_step import session
from tools.step_data import check, sha
from tools.train_step import write_json

BUNDLE = Path("releases/g1-step-v1/G1-Step.zip")
RELEASE = "584c0f1a3388df43c7ee5e397fd4037f7f434673bebca60a0ddfd0dc1b214b55"
ROOT = Path("runs/g1_fusion")
# These semantic points are only valid for the two exported graphs in this release.
MODELS = {"s1": "d3e96ad123a5d1a556e6639d5211ccd513f0b0d6edb83869888eb191571392db",
          "s2": "7599c963bb647bd08a1512ee97630889dda1c64f28331e76b00844f7eaaa63ec"}
LIPS = {"/Sub_2_output_0": "near", "/Sub_3_output_0": "far"}


def attach(source: bytes, seed: str):
    """Keep the 997-feature actor and visibility test. Only change the two geometric operands."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != MODELS[seed]:
        raise ValueError("Only the two frozen Step v1 ONNX graphs are supported")
    model = onnx.load_model_from_string(source)
    graph = model.graph
    if (graph.input[0].name != "obs" or graph.output[0].name != "actions"
            or graph.node[-1].op_type != "Add" or graph.node[-1].input[0] != "/base/Add_1_output_0"):
        raise ValueError("Unexpected graph topology")
    props = {x.key: x.value for x in model.metadata_props}
    graph.input[0].type.tensor_type.shape.dim[1].dim_value = 999
    constants = {"sizes": np.array([997, 1, 1], dtype=np.int64),
                 "max_shift": np.array([.35], dtype=np.float32)}
    for name, value in constants.items():
        graph.initializer.append(numpy_helper.from_array(value, name="fusion_"+name))
    expected = dict(near=0, far=0)
    for node in graph.node:
        for j, key in enumerate(node.input):
            if key == "obs":
                node.input[j] = "fusion_obs"
            if key in LIPS:
                node.input[j] = "fusion_"+LIPS[key]
                expected[LIPS[key]] += 1
    if expected != dict(near=4, far=4):
        raise ValueError("Changed number of references to bank edges")
    graph.node.insert(0, helper.make_node("Split", ["obs", "fusion_sizes"],
                                          ["fusion_obs", "fusion_near", "fusion_far"], axis=1))
    graph.node[-1].output[0] = "fusion_corrected"

    def op(kind, name, *args):
        graph.node.append(helper.make_node(kind, list(args), [name]))
        return name

    # Reject stale, crossed or implausibly distant lips without ever replacing the raw scan.
    ok = op("Less", "fusion_ordered", "fusion_near", "fusion_far")
    for original, side in LIPS.items():
        error = op("Sub", side+"_error", "fusion_"+side, original)
        absolute = op("Abs", side+"_abs", error)
        sane = op("LessOrEqual", side+"_bounded", absolute, "fusion_max_shift")
        ok = op("And", side+"_valid", ok, sane)
    op("Where", "actions", ok, "fusion_corrected", "/base/Add_1_output_0")
    props.update(fusion_contract=CONTRACT, fusion_source_sha256=digest,
                 fusion_edges="obs[997:999]=near,far metres; -9,-9 bypass",
                 fusion_header_sha256=sha(Path("cpp_deploy/include/edge_history.hpp")),
                 run_path="supermimic_g1_fusion_"+seed)
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def load_predictor(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Changed phase weights")
    model = PhaseModel()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def predict(session_, features):
    return np.concatenate([session_.run(["actions"], {"obs": x[None]})[0] for x in features])


@torch.inference_mode()
def validate(folder, data, seed):
    base, step, fused = [session(folder/k/"perceptive.onnx") for k in
                         ("base_"+seed, "step_"+seed, "fusion_"+seed)]
    meta = fused.get_modelmeta().custom_metadata_map
    scale = np.array(meta["action_scale"].split(","), np.float32)
    model = load_predictor((folder/("fusion_"+seed)/"phase.pt").read_bytes(), meta["step_phase_sha256"])
    records = json.loads((data/"index.json").read_bytes())["episodes"]
    trials = samples = active = altered = 0
    worst = 0.
    for r in records:
        if (r["actor"],r["split"],r["profile"]) != ("default_"+seed,"regression","combined"):
            continue
        check(data/r["file"],r["sha256"])
        with np.load(data/r["file"], allow_pickle=False) as d:
            x, ts = d["obs"], d["tick"]*2000
        edges = filter_history(x[:,934:], x[:,930], ts, ts)
        raw = measure(x[:,934:])
        x, edges, raw = x[::6], edges[::6], raw[::6]
        phase = model(torch.from_numpy(x)).numpy()
        ref = predict(base, x)
        original = predict(step, x)
        frozen = predict(fused, np.column_stack((x,raw)))
        if not np.array_equal(frozen, original):
            raise ValueError("Feeding single-frame lips must exactly restore the released policy")
        out = predict(fused, np.column_stack((x, edges)))
        ctl = corrections(phase,x,edges,float(meta["step_lift_gain"]),float(meta["step_reach_gain"]))
        error = float(np.abs(out-(ref+ctl["delta"]/scale)).max())
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Policy mismatch {error}")
        if r["scene"] != "gap" and not np.array_equal(ref,out):
            raise ValueError("Non-gap changed")
        worst = max(worst,error)
        active += int((np.abs(ctl["delta"])>1e-6).any(1).sum())
        altered += int((out!=original).any(1).sum())
        trials += 1
        samples += len(x)
    if trials != 13 or not 0 < altered <= samples or not active:
        raise ValueError("Insufficient coverage")
    return dict(regression_episodes=trials, frames=samples, active=active, changed=altered,
                single_frame_exact=True, max_oracle_error=worst)


def export(root, bundle, data):
    check(bundle, RELEASE)
    dest = root/"models"
    if dest.exists():
        raise FileExistsError(dest)
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive, tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)/"models"
        for seed in MODELS:
            for role in ("step","base","fusion"):
                (folder/(role+"_"+seed)).mkdir(parents=True)
            for role in ("base","step"):
                name = role+"_"+seed
                (folder/name/"perceptive.onnx").write_bytes(archive.read("models/"+name+"/perceptive.onnx"))
            model = folder/("fusion_"+seed)
            file = model/"perceptive.onnx"
            source = (folder/("step_"+seed)/file.name).read_bytes()
            file.write_bytes(attach(source,seed))
            (model/"phase.pt").write_bytes(archive.read("train/"+seed+"/phase.pt"))
            info = dict(contract=CONTRACT,sha256=sha(file),bundle=RELEASE,source_sha256=MODELS[seed],
                        header_sha256=sha(Path("cpp_deploy/include/edge_history.hpp")),
                        phase_sha256=sha(model/"phase.pt"),reference_sha256=sha(Path("fusion_policy.py")),
                        **validate(folder,data,seed))
            write_json(model/"manifest.json",info)
            print(seed,info,flush=True)
        folder.rename(dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--bundle",type=Path,default=BUNDLE)
    parser.add_argument("--data",type=Path,default=Path("runs/g1_step/data"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    export(args.root,args.bundle,args.data)
