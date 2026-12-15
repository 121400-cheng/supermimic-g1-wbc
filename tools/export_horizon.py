"""Attach and validate the seven Horizon ablations without modifying any historical actor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import torch

from horizon_policy import FACTORS, HorizonHead
from residual_dynamics import ResidualDynamics
from uncertainty_policy import UncertaintyModel
from tools import eval_horizon as ev, export_lead as prior
from tools.export_fusion import predict
from tools.export_step import session
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_horizon")
REVIEW = Path("review/g1-horizon")
ARMS = tuple(k for k in FACTORS if k != "lead")


def read(path):
    return json.loads(path.read_bytes())


def model_path(name):
    check(ev.SOURCE/"summary.json", ev.SOURCE_SUMMARY)
    info = read(ev.SOURCE/"summary.json")["models"][name]
    path = ev.SOURCE/info["relative_path"]
    check(path, info["sha256"])
    return path


def head(root, review, arm, seed):
    lead, source = prior.head(prior.ROOT, prior.REVIEW, "lead", seed)
    other = "s2" if seed == "s1" else "s1"
    peer, alt = prior.head(prior.ROOT, prior.REVIEW, "lead", other)
    fit = read(review/"residual.json")["models"][seed]
    risk = read(review/"uncertainty.json")
    pulse = read(review/"impulse.json")
    require(pulse["summary_sha256"] == ev.SOURCE_SUMMARY and pulse["steps"] == 8 and pulse["step_ms"] == 20
            and fit["recipe"]["servo_sha256"] == source["servo_sha256"]
            and fit["recipe"]["index_sha256"] == prior.INDEX, "Different plant or training data")
    check(Path("tools/identify_horizon.py"), pulse["source_sha256"])
    check(Path("residual_dynamics.py"), fit["recipe"]["network_sha256"])

    def restore(cls, path, expected):
        check(path, expected)
        model = cls()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
        return model.eval().requires_grad_(False)

    dynamics = restore(ResidualDynamics, root/"train"/seed/"residual.pt", fit["sha256"])
    calibration = restore(UncertaintyModel, root/"train"/"uncertainty.pt", risk["sha256"])
    policy = HorizonHead(lead, peer.touchdown, calibration, dynamics, pulse["kernel"], arm)
    manifest = dict(arm=arm, seed=seed, factors=list(FACTORS[arm]), base_sha256=source["base_sha256"],
                    reference_sha256=sha(model_path("lead_"+seed)), header_sha256=source["header_sha256"],
                    controller_sha256=sha(Path("horizon_policy.py")), lead_policy_sha256=source["policy_sha256"],
                    touchdown_sha256=source["touchdown_sha256"], peer_sha256=alt["touchdown_sha256"],
                    risk_sha256=risk["sha256"], risk_code_sha256=sha(Path("uncertainty_policy.py")),
                    residual_sha256=fit["sha256"], dynamics_sha256=fit["recipe"]["network_sha256"],
                    impulse_sha256=sha(review/"impulse.json"), servo_sha256=source["servo_sha256"])
    return policy.eval().requires_grad_(False), manifest


def graph(base, model, info):
    graph = onnx.load_model_from_string(prior.graph(base, model, info))
    meta = {p.key: p.value for p in graph.metadata_props}
    meta["run_path"] = "supermimic_g1_horizon_"+info["arm"]+"_"+info["seed"]
    meta["horizon_factors"] = ",".join(str(n) for n in info["factors"])
    meta["horizon_reference_sha256"] = info["reference_sha256"]
    onnx.helper.set_model_props(graph, meta)
    onnx.checker.check_model(graph)
    return graph.SerializeToString()


@torch.inference_mode()
def export(root, review, arms):
    dest = root/"models"
    dest.mkdir(exist_ok=True, parents=True)
    for seed in ("s1", "s2"):
        base_file, lead_file = [model_path(k+"_"+seed) for k in ("base", "lead")]
        x, gap = prior.samples(seed)
        # Identical subsample for every variant. Include every active interval in this subsample.
        x, gap = x[::2], gap[::2]
        base = predict(session(base_file), x[:, :997])
        reference = predict(session(lead_file), x)
        tx, ref = torch.from_numpy(x), torch.from_numpy(base)
        original = head(root, review, "lead", seed)[0](tx, ref).numpy()
        np.testing.assert_allclose(original, reference, atol=1.e-4, rtol=0)
        for arm in arms:
            name = arm+"_"+seed
            policy, info = head(root, review, arm, seed)
            folder = dest/name
            if folder.exists():
                old = read(folder/"manifest.json")
                require(all(old[k] == v for k, v in info.items()), "Existing model is from a different campaign")
                check(folder/"perceptive.onnx", old["sha256"])
                continue
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                staged = Path(tmp)/name
                staged.mkdir()
                model = staged/"perceptive.onnx"
                model.write_bytes(graph(base_file, policy, info))
                actor = session(model)
                expected = policy.diagnose(tx, ref)
                candidate = predict(actor, x)
                diff = float(np.abs(candidate-expected["action"].numpy()).max())
                active = (abs(candidate-base) > 1.e-6).any(1)
                changed = (abs(candidate-reference) > 1.e-5).any(1)
                require(diff < 1.e-4 and active.any() and np.array_equal(candidate[~gap], base[~gap]),
                        f"Mismatch for {name}, max error {diff}")
                for pair in ((-9., -9.), (.8, .7), (2., 2.2)):
                    probe = x[active][:8].copy()
                    probe[:, -2:] = pair
                    require(np.array_equal(predict(actor, probe), base[active][:8]), "Invalid boundary did not bypass")
                info.update(sha256=sha(model), frames=len(x), max_action_error=diff,
                            active=int(active.sum()), changed_from_lead=int(changed.sum()))
                write_json(staged/"manifest.json", info)
                staged.rename(folder)
                print(name, info["active"], info["changed_from_lead"], diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--review", type=Path, default=REVIEW)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    torch.set_num_threads(1)
    export(args.root, args.review, args.arms)
