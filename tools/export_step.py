"""Export the trained Step ablation pair with the previous actor's exact G1 control ABI."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from loco4d_policy import PerceptiveDeployOnnx
from step_policy import PhaseModel, StepPolicy
from tools.export_aligned import WIDTHS, _max_error
from tools.step_data import SUMMARY, check, sha
from tools.train_step import EPOCHS, SEEDS, write_json

BASE = Path("runs/g1_foothold")
PRIOR = Path("runs/g1_stride/eval/summary.json")


def session(path):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    return ort.InferenceSession(str(path),settings,providers=["CPUExecutionProvider"])


def weights(file):
    return torch.load(file,map_location="cpu",weights_only=True)


def inputs(root,seed):
    name = f"control_{seed}"
    model = BASE/"models"/name/"perceptive.onnx"
    state = BASE/"train"/name/"actor_perceptive.pt"
    phase = root/"train"/seed/"phase.pt"
    check(PRIOR,SUMMARY)
    check(model,json.loads(PRIOR.read_bytes())["models"][f"default_{seed}"]["sha256"])
    props = session(model).get_modelmeta().custom_metadata_map
    check(state,props["source_checkpoint_sha256"])
    return model,state,phase,props


def build(root,checkpoints,seed,lift_gain,reach_gain):
    from perceptive_wbc import PerceptiveResidualLoco4DActor, build_base_flagship_actor

    model,state,phase,props = inputs(root,seed)
    fitted = weights(phase)
    if fitted["recipe"]["seed"]!=SEEDS[seed] or fitted["epoch"]!=EPOCHS:
        raise ValueError("Wrong predictor seed or training duration")
    check(root/"data/index.json",fitted["recipe"]["index_sha256"])
    network = PhaseModel()
    network.load_state_dict(fitted["model"],strict=True)
    actor = PerceptiveResidualLoco4DActor(build_base_flagship_actor(checkpoints/"unified_flagship_g1","cpu"))
    actor.load_state_dict(weights(state),strict=True)
    scale = [float(s) for s in props["action_scale"].split(",")]
    policy = StepPolicy(PerceptiveDeployOnnx(actor,WIDTHS),network,scale,lift_gain,reach_gain)
    return policy.eval(),props,model,phase


def parameters(root,name):
    arm,seed = name.split("_")
    if arm not in ("lift","step") or seed not in SEEDS:
        raise ValueError("Unknown step policy")
    gains = json.loads((root/"gains.json").read_bytes())
    check(root/"train"/seed/"phase.pt",gains["predictors"][seed])
    return seed,gains["lift_gain"],gains["reach_gain"] if arm=="step" else 0.


def load_policy(root,checkpoints,name):
    seed,lift,reach = parameters(root,name)
    folder = root/"models"/name
    doc = json.loads((folder/"manifest.json").read_bytes())
    check(folder/"perceptive.onnx",doc["onnx_sha256"])
    policy,_,model,phase = build(root,checkpoints,seed,lift,reach)
    check(model,doc["base_sha256"])
    check(phase,doc["phase_sha256"])
    if doc["name"]!=name or (doc["lift_gain"],doc["reach_gain"])!=(lift,reach):
        raise ValueError("Gain mismatch")
    return policy


def graph(policy,props):
    buf = io.BytesIO()
    torch.onnx.export(policy,torch.zeros(1,997),buf,input_names=["obs"],output_names=["actions"],
                      opset_version=17,dynamo=False)
    model = onnx.load_model_from_string(buf.getvalue())
    onnx.helper.set_model_props(model,props)
    onnx.checker.check_model(model)
    return model.SerializeToString()


@torch.inference_mode()
def validate(root,seed,policy,model,base):
    old,new = session(base),session(model)
    count,changed,worst = 0,0,0.
    rows = json.loads((root/"data/index.json").read_bytes())["episodes"]
    for row in rows:
        if row["actor"]!=f"default_{seed}" or row["split"]!="regression" or row["profile"]!="combined":
            continue
        path = root/"data"/row["file"]
        check(path,row["sha256"])
        with np.load(path,allow_pickle=False) as d:
            batch = d["obs"][::10]
        with torch.no_grad():
            expected = policy.diagnose(torch.from_numpy(batch))
        for i,single in enumerate(batch):
            obs = {"obs":single[None]}
            ref = old.run(None,obs)[0]
            out = new.run(None,obs)[0]
            _max_error(expected["base"][i:i+1].numpy(),ref)
            worst = max(worst,_max_error(expected["action"][i:i+1].numpy(),out))
            active = bool(expected["delta_rad"][i].abs().max()>0)
            if (row["scene"]!="gap" and active) or (not active and not np.array_equal(out,ref)):
                raise ValueError("Inactive correction changed a reference output")
            count += 1
            changed += int(active)
    if not 0<changed<count:
        raise ValueError("Missing active or inactive samples")
    return dict(max_action_error=worst,checked=count,active=changed)


def export(root,checkpoints,name,folder,seed,lift,reach):
    if folder.exists():
        raise FileExistsError(folder)
    policy,props,base,phase = build(root,checkpoints,seed,lift,reach)
    info = dict(name=name,lift_gain=lift,reach_gain=reach,phase_sha256=sha(phase),
                base_sha256=sha(base),policy_sha256=sha(Path("step_policy.py")))
    props.update({f"step_{key}":str(v) for key,v in info.items()})
    props["run_path"] = f"supermimic_g1_step_{name}"
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp)/name
        dest.mkdir()
        file = dest/"perceptive.onnx"
        file.write_bytes(graph(policy,props))
        info.update(onnx_sha256=sha(file),**validate(root,seed,policy,file,base))
        write_json(dest/"manifest.json",info)
        dest.rename(folder)
    print(name,lift,reach,info["max_action_error"],flush=True)
    return info


def final_export(root,checkpoints):
    for seed in SEEDS:
        for arm in ("lift","step"):
            name = f"{arm}_{seed}"
            export(root,checkpoints,name,root/"models"/name,*parameters(root,name))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--checkpoint-root",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    final_export(args.root,args.checkpoint_root)
