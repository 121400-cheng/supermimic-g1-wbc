"""Build ONNX Relay ablations and test a conditional bypass of the entire correction graph."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch

from relay_policy import FACTORS, RelayHead
from tools import export_horizon as previous
from tools.eval_relay import ROOT, REVIEW, SOURCE_SHA, ROLES, SEEDS, read, source_docs, model_path
from tools.export_fusion import predict
from tools.export_step import session
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json


def head(arm, seed, review=REVIEW):
    old, _ = source_docs()
    frozen, provenance = previous.head(previous.ROOT, previous.REVIEW, "horizon", seed)
    manifest = read(model_path(ROOT, old, "horizon_"+seed).parent/"manifest.json")
    require(all(manifest[k] == v for k, v in provenance.items()), "Not the original Horizon policy")
    contact, torque = (read(review/(k+".json")) for k in ("contact", "torque"))
    require(contact["summary_sha256"] == SOURCE_SHA and torque["index_sha256"] == previous.prior.INDEX,
            "Wrong calibration campaign")
    for path, expected in (("relay_contact.py", contact["controller_sha256"]),
                           ("relay_torque.py", torque["guard_sha256"]),
                           ("tools/fit_relay_contact.py", contact["source_sha256"]),
                           ("tools/fit_relay_torque.py", torque["script_sha256"])):
        check(Path(path), expected)
    policy = RelayHead(frozen, contact, torque, arm).eval().requires_grad_(False)
    require(np.allclose(policy.guard.scale.flatten().numpy(), frozen.lead.scale[torque["indices"]].numpy(),
                        rtol=0, atol=1.e-7), "Torque guard joint scaling drift")
    info = dict(arm=arm, seed=seed, factors=list(FACTORS[arm]), base_sha256=provenance["base_sha256"],
                reference_sha256=manifest["sha256"], header_sha256=provenance["header_sha256"],
                policy_sha256=sha(Path("relay_policy.py")), export_sha256=sha(Path(__file__)),
                contact_sha256=sha(review/"contact.json"), torque_sha256=sha(review/"torque.json"))
    return policy, info


def branch(raw):
    """A missing/reversed edge makes Lead.valid false for every foot. Execute only Base in that case."""
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    first = next(i for i, n in enumerate(graph.node) if n.output == ["reference"])+1
    prefix, extra = list(graph.node[:first]), list(graph.node[first:])
    require(extra and extra[-1].output == ["actions"] and extra[-1].op_type == "Where",
            "Action fallback contract changed")
    extra[-1].output[0] = "relay_bias_action"

    def result(name):
        return [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 29])]

    then = helper.make_graph(extra, "ordered_lips", [], result("relay_bias_action"))
    identity = helper.make_node("Identity", ["reference"], ["relay_base_only"])
    otherwise = helper.make_graph([identity], "missing_lips", [], result("relay_base_only"))
    for axis in (0, 1):
        graph.initializer.append(numpy_helper.from_array(np.array(axis, dtype=np.int64), f"lip_index{axis}"))
        prefix.append(helper.make_node("Gather", ["edges", f"lip_index{axis}"], [f"lip{axis}"], axis=1))
    prefix.extend([helper.make_node("Less", ["lip0", "lip1"], ["ordered"]),
                   helper.make_node("If", ["ordered"], ["actions"], then_branch=then, else_branch=otherwise)])
    del graph.node[:]
    graph.node.extend(prefix)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def reference_graph(base_file, model, info):
    graph = onnx.load_model_from_string(previous.prior.graph(base_file, model, info))
    props = {p.key: p.value for p in graph.metadata_props}
    props.update(run_path="supermimic_g1_relay_"+info["arm"]+"_"+info["seed"])
    helper.set_model_props(graph, props)
    return graph.SerializeToString()


@torch.inference_mode()
def export(root, review, arms):
    old, _ = source_docs()
    dest = root/"models"
    dest.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        x, gap = previous.prior.samples(seed)
        x, gap = x[::2], gap[::2]
        base_file = previous.model_path("base_"+seed)
        base = predict(session(base_file), x[:, :997])
        tx, ref = torch.from_numpy(x), torch.from_numpy(base)
        origin = predict(session(model_path(root, old, "horizon_"+seed)), x)
        frozen = head("horizon", seed, review)[0]
        np.testing.assert_allclose(frozen(tx, ref).numpy(), origin, atol=.0001, rtol=0)
        for arm in arms:
            name = arm+"_"+seed
            model, info = head(arm, seed, review)
            folder = dest/name
            if folder.exists():
                report = read(folder/"manifest.json")
                require(all(report[k] == v for k, v in info.items()), "Existing model changed")
                check(folder/"perceptive.onnx", report["sha256"])
                continue
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                staged = Path(tmp)/name
                staged.mkdir()
                model_file = staged/"perceptive.onnx"
                plain = reference_graph(base_file, model, info)
                model_file.write_bytes(branch(plain))
                actor = session(model_file)
                actual = predict(actor, x)
                expected = model(tx, ref).numpy()
                diff = float(np.abs(expected-actual).max())
                active = (abs(actual-base) > 1.e-6).any(1)
                changed = (abs(actual-origin) > 1.e-5).any(1)
                require(active.any() and np.array_equal(actual[~gap], base[~gap])
                        and np.isfinite(actual).all(), "Invalid activation or non-gap correction")
                for edges in ((-9., -9.), (.8, .7), (2., 2.2)):
                    probe = x[active][:12].copy()
                    probe[:, -2:] = edges
                    require(np.array_equal(predict(actor, probe), base[active][:12]), "Invalid-edge response")
                direct = Path(tmp)/"direct.onnx"
                direct.write_bytes(plain)
                unbranched = predict(session(direct), x)
                require(np.array_equal(unbranched, actual), "Conditional dispatch changed an action")
                if arm == "relay":
                    direct.rename(staged/"direct.onnx")
                info.update(sha256=sha(model_file), frames=len(x), active=int(active.sum()),
                            bypass=int((x[:, -2] >= x[:, -1]).sum()), changed_from_horizon=int(changed.sum()),
                            max_action_error=diff, max_dispatch_error=0., direct_sha256=sha(staged/"direct.onnx")
                            if arm == "relay" else None)
                write_json(staged/"manifest.json", info)
                staged.rename(folder)
                print(name, info["active"], info["changed_from_horizon"], diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--review", type=Path, default=REVIEW)
    p.add_argument("--arms", nargs="+", choices=ROLES[2:], default=ROLES[2:])
    args = p.parse_args()
    torch.set_num_threads(1)
    export(args.root, args.review, args.arms)
