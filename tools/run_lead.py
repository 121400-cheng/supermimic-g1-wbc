"""Run the extracted G1 Lead offline demonstration with NumPy and ONNX Runtime CPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ACTORS = ("lead_s1", "lead_s2")
PAYLOAD = {"README.md", "run_lead.py", "fusion_policy.py", "edge_history.hpp"} | {
    f"models/{actor}/{name}" for actor in ACTORS
    for name in ("manifest.json", "perceptive.onnx", "touchdown.pt", "example.npz")
}
WARMUP, FRAMES, ATOL = 4, 60, 1e-4
PROVENANCE = ("arm", "seed", "base_sha256", "fusion_sha256", "phase_sha256",
              "touchdown_sha256", "servo_sha256", "fit_sha256", "policy_sha256",
              "predictor_sha256", "header_sha256")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root):
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = [f"{sha(root / name)}  {name}" for name in sorted(PAYLOAD)]
    if lines != expected:
        raise ValueError("The demo payload does not match SHA256SUMS")


def load(root, actor):
    import onnxruntime as ort
    from fusion_policy import CONTRACT

    folder = root / "models" / actor
    info = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "perceptive.onnx"
    if (info["arm"] != "lead" or actor != "lead_" + info["seed"] or info["sha256"] != sha(path)
            or info["touchdown_sha256"] != sha(folder / "touchdown.pt")
            or info["header_sha256"] != sha(root / "edge_history.hpp")):
        raise ValueError(f"Wrong model or predictor for {actor}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    (x,), (y,) = session.get_inputs(), session.get_outputs()
    meta = session.get_modelmeta().custom_metadata_map
    if ((x.name, x.type, x.shape) != ("obs", "tensor(float)", [1, 999])
            or (y.name, y.type, y.shape) != ("actions", "tensor(float)", [1, 29])
            or meta.get("fusion_contract") != CONTRACT
            or any(meta.get("lead_" + key) != info[key] for key in PROVENANCE)):
        raise ValueError(f"Unexpected ONNX interface or metadata for {actor}")
    scale = np.array(meta["action_scale"].split(","), dtype=np.float32)
    if scale.shape != (29,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid joint scales")
    return session, scale


def error(label, actual, expected, atol=ATOL):
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, rtol=0, atol=atol)):
        raise ValueError(f"Mismatch against {label}")
    return float(np.max(np.abs(actual - expected)))


def replay(root, actor):
    from fusion_policy import UNAVAILABLE, filter_history

    model, scale = load(root, actor)
    with np.load(root / "models" / actor / "example.npz", allow_pickle=False) as d:
        obs, now, base, fusion = d["obs"], d["now_us"], d["base"], d["fusion"]
        if (obs.shape != (WARMUP + FRAMES, 997) or obs.dtype != np.float32 or not np.isfinite(obs).all()
                or now.shape != (len(obs),) or now.dtype.kind not in "iu" or not (np.diff(now) == 20000).all()
                or fusion.shape != (FRAMES, 29) or not np.isfinite(fusion).all()):
            raise ValueError("Invalid 50 Hz sample")
        edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[WARMUP:]
        edge_error = error("edge reference", edges, d["edges"], atol=1e-6)
        packets = np.column_stack((obs[WARMUP:], edges))

        def infer(x):
            return np.concatenate([model.run(["actions"], {"obs": row[None]})[0] for row in x])

        actions = infer(packets)
        action_error = error("PyTorch reference", actions, d["lead"])
        invalid = edges[:, 0] == UNAVAILABLE
        active = np.max(np.abs(actions - base), axis=1) > ATOL
        changed = np.max(np.abs(actions - fusion), axis=1) > ATOL
        if not (invalid.any() and active.any() and changed.any()):
            raise ValueError("Insufficient active or fallback examples")
        error("natural fallback", actions[invalid], base[invalid])
        # Exercise the same frames with missing, crossed and implausible edge coordinates.
        fallback_error = 0.
        for pair in ((UNAVAILABLE, UNAVAILABLE), (.8, .7), (2., 2.2)):
            packets[:, -2:] = pair
            fallback_error = max(fallback_error, error("Base", infer(packets), base))
    return dict(actor=actor, frames=FRAMES, active=int(active.sum()), changed_vs_fusion=int(changed.sum()),
                natural_fallback=int(invalid.sum()), forced_fallback=3 * FRAMES,
                max_edge_error_m=edge_error, max_action_error=action_error, max_fallback_error=fallback_error,
                peak_target_change_rad=float(np.max(np.abs((actions - base) * scale))))


def main():
    root = Path(__file__).resolve().parent
    verify_files(root)
    sys.path.insert(0, str(root))
    for actor in ACTORS:
        print(json.dumps(replay(root, actor), allow_nan=False))
    print("PASS: experimental simulation replay only. No hardware deployment validation.")


if __name__ == "__main__":
    main()
