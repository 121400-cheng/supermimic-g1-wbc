"""Offline G1 Fusion example. Run from the extracted archive with NumPy and ONNX Runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ACTORS = ("fusion_s1", "fusion_s2")
FILES = ("perceptive.onnx", "manifest.json", "phase.pt", "example.npz")
PAYLOAD = {"README.md", "edge_history.hpp", "fusion_policy.py", "run_fusion.py"} | {
    f"models/{name}/{file}" for name in ACTORS for file in FILES
}
WARMUP, N, ATOL = 4, 32, 1e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root):
    paths = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        if path not in PAYLOAD or path in paths or sha(root / path) != digest:
            raise ValueError(f"Unexpected, duplicate or damaged file: {path}")
        paths.add(path)
    if paths != PAYLOAD:
        raise ValueError(f"Missing checksums: {sorted(PAYLOAD - paths)}")


def session(path, width):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    (x,), (y,) = model.get_inputs(), model.get_outputs()
    if ((x.name, x.type, x.shape) != ("obs", "tensor(float)", [1, width])
            or (y.name, y.type, y.shape) != ("actions", "tensor(float)", [1, 29])):
        raise ValueError(f"Unexpected tensor layout: {path}")
    return model


def predict(model, x):
    return np.concatenate([model.run(["actions"], {"obs": row[None]})[0] for row in x])


def error(label, actual, expected, tolerance=ATOL):
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, atol=tolerance, rtol=0)):
        raise ValueError(f"{label}: mismatch against saved reference")
    return float(np.max(np.abs(actual - expected)))


def replay(root, actor):
    from fusion_policy import CONTRACT, UNAVAILABLE, filter_history, measure

    folder = root / "models" / actor
    manifest = json.loads((folder / "manifest.json").read_bytes())
    model = session(folder / "perceptive.onnx", 999)
    meta = model.get_modelmeta().custom_metadata_map
    if not (meta["fusion_contract"] == manifest["contract"] == CONTRACT
            and meta["step_name"] == "step_" + actor[-2:]
            and meta["fusion_source_sha256"] == manifest["source_sha256"]
            and meta["fusion_header_sha256"] == manifest["header_sha256"] == sha(root / "edge_history.hpp")
            and meta["step_phase_sha256"] == manifest["phase_sha256"] == sha(folder / "phase.pt")
            and manifest["reference_sha256"] == sha(root / "fusion_policy.py")
            and manifest["sha256"] == sha(folder / "perceptive.onnx")):
        raise ValueError(f"Model metadata mismatch for {actor}")
    scale = np.array(meta["action_scale"].split(","), dtype=np.float32)
    if scale.shape != (29,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid action scales")
    with np.load(folder / "example.npz", allow_pickle=False) as demo:
        obs, now = demo["obs"], demo["now_us"]
        if (obs.shape != (N + WARMUP, 997) or obs.dtype != np.float32 or not np.isfinite(obs).all()
                or now.shape != (len(obs),) or now.dtype.kind not in "iu" or not (np.diff(now) == 20000).all()):
            raise ValueError("Expected a continuous 50 Hz sample")
        edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[WARMUP:]
        edge_error = error("Filtered edges", edges, demo["edges"], tolerance=1e-6)
        x = obs[WARMUP:]
        actions = predict(model, np.column_stack((x, edges)))
        single = predict(model, np.column_stack((x, measure(x[:, 934:]))))
        bypass = predict(model, np.column_stack((x, np.full_like(edges, UNAVAILABLE))))
        maximum = max(error("Fusion", actions, demo["fusion"]),
                      error("Single scan", single, demo["step"]),
                      error("Forced fallback", bypass, demo["base"]))
    fallback = edges[:, 0] == UNAVAILABLE
    active = np.max(np.abs(actions - bypass), axis=1) > ATOL
    temporal = np.max(np.abs(actions - single), axis=1) > ATOL
    if not (active.any() and temporal.any() and fallback.any()):
        raise ValueError("Insufficient intervention or fallback coverage")
    error("Natural fallback", actions[fallback], bypass[fallback])
    return dict(actor=actor, frames=N, active=int(active.sum()), natural_fallback=int(fallback.sum()),
                changed_vs_step=int(temporal.sum()), max_edge_error_m=edge_error,
                max_action_error=maximum, peak_target_change_rad=float(np.max(np.abs((actions - bypass) * scale))))


def main():
    root = Path(__file__).resolve().parent
    verify_files(root)
    sys.path.insert(0, str(root))  # Also works in isolated mode (python -I).
    for actor in ACTORS:
        print(json.dumps(replay(root, actor), allow_nan=False))
    print("PASS: offline simulation replay only. No hardware deployment validation.")


if __name__ == "__main__":
    main()
