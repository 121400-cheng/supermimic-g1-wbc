"""Offline Horizon example. Run this script from the extracted G1-Horizon archive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ACTORS = ("horizon_s1", "horizon_s2")
PAYLOAD = {"README.md", "run_horizon.py", "fusion_policy.py", "edge_history.hpp"} | {
    f"models/{actor}/{file}" for actor in ACTORS
    for file in ("manifest.json", "perceptive.onnx", "example.npz")
}
PROVENANCE = ("arm", "seed", "factors", "base_sha256", "reference_sha256", "header_sha256",
              "controller_sha256", "lead_policy_sha256", "touchdown_sha256", "peer_sha256",
              "risk_sha256", "risk_code_sha256", "residual_sha256", "dynamics_sha256",
              "impulse_sha256", "servo_sha256")
WARMUP, FRAMES, ATOL = 4, 60, 1e-4
INVALID = ((-9., -9.), (.8, .7), (2., 2.2))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root):
    expected = [f"{sha(root / name)}  {name}" for name in sorted(PAYLOAD)]
    if (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() != expected:
        raise ValueError("Incomplete or changed Horizon payload")


def load(root, actor):
    import onnxruntime as ort
    from fusion_policy import CONTRACT

    folder = root / "models" / actor
    manifest = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "perceptive.onnx"
    if (manifest["arm"] != "horizon" or actor != "horizon_" + manifest["seed"]
            or manifest["factors"] != [1, 1, 1] or manifest["sha256"] != sha(path)
            or manifest["header_sha256"] != sha(root / "edge_history.hpp")):
        raise ValueError(f"Wrong model or header for {actor}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    (x,), (y,) = session.get_inputs(), session.get_outputs()
    meta = session.get_modelmeta().custom_metadata_map
    if ((x.name, x.type, x.shape) != ("obs", "tensor(float)", [1, 999])
            or (y.name, y.type, y.shape) != ("actions", "tensor(float)", [1, 29])
            or meta.get("fusion_contract") != CONTRACT or meta.get("horizon_factors") != "1,1,1"
            or meta.get("horizon_reference_sha256") != manifest["reference_sha256"]
            or any(meta.get("lead_" + key) != str(manifest[key]) for key in PROVENANCE)):
        raise ValueError(f"Unexpected ONNX contract for {actor}")
    scale = np.array(meta["action_scale"].split(","), dtype=np.float32)
    if scale.shape != (29,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid joint scale")
    return session, scale


def error(label, actual, reference, threshold=ATOL):
    if (actual.shape != reference.shape or not np.isfinite(actual).all()
            or not np.allclose(actual, reference, atol=threshold, rtol=0)):
        raise ValueError(f"Mismatch against {label}")
    return float(np.max(np.abs(actual - reference)))


def fallback(infer, packets, actions, base):
    """Allow numeric variation across runtimes, require exact bypass within this runtime."""
    result, peak = None, 0.
    probe = packets.copy()
    for pair in INVALID:
        probe[:, -2:] = pair
        candidate = infer(probe)
        peak = max(peak, error("Base", candidate, base))
        if result is not None and not np.array_equal(candidate, result):
            raise ValueError("Inconsistent response to invalid banks")
        result = candidate
    absent = packets[:, -2] == -9.
    if not absent.any() or not np.array_equal(actions[absent], result[absent]):
        raise ValueError("Missing or incorrect natural bypass")
    return peak


def replay(root, actor):
    from fusion_policy import filter_history

    model, scale = load(root, actor)
    with np.load(root / "models" / actor / "example.npz", allow_pickle=False) as d:
        obs, now, base, lead = d["obs"], d["now_us"], d["base"], d["lead"]
        if (obs.shape != (FRAMES + WARMUP, 997) or obs.dtype != np.float32 or not np.isfinite(obs).all()
                or now.shape != (len(obs),) or now.dtype.kind not in "iu" or not (np.diff(now) == 20000).all()
                or lead.shape != (FRAMES, 29) or not np.isfinite(lead).all()):
            raise ValueError("Invalid 50 Hz example")
        edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[WARMUP:]
        edge_error = error("full edge history", edges, d["edges"], 1e-6)
        packets = np.column_stack((obs[WARMUP:], edges))

        def infer(x):
            return np.concatenate([model.run(["actions"], {"obs": row[None]})[0] for row in x])

        actions = infer(packets)
        action_error = error("PyTorch", actions, d["horizon"])
        fallback_error = fallback(infer, packets, actions, base)
    active = np.max(np.abs(actions - base), axis=1) > ATOL
    changed = np.max(np.abs(actions - lead), axis=1) > ATOL
    if not (active.any() and changed.any()):
        raise ValueError("Example did not exercise Horizon corrections")
    return dict(actor=actor, frames=FRAMES, active=int(active.sum()), changed_vs_lead=int(changed.sum()),
                natural_fallback=int((edges[:, 0] == -9.).sum()), forced_fallback=FRAMES * len(INVALID),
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
