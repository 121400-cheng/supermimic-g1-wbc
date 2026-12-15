"""Offline numerical checks for six 997-input G1 simulation baselines."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
STAGES = ("showcase", "ascent", "alignment", "adaptation", "foothold", "stride")
META = ("joint_names", "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inputs():
    for name, height in (("flat", 0), ("low_step", .05), ("high_step", .15),
                         ("gap", -.60), ("outlier", 0)):
        x = np.zeros((1, 997), dtype=np.float32)
        x[0, 2:30:3] = -1
        x[0, 930:934] = (.58, 0, 0, .73)
        x[0, 934:].reshape(7, 9)[:, 4:6] = height
        if name != "flat":
            x[0, 30:930] = np.linspace(-.08, .08, 900, dtype=np.float32)
        if name == "outlier":
            x[0, 60 + 9 * 29:62 + 9 * 29] = (1000, -1000)
        yield name, x


def evaluate(path, expected):
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    (x,), (y,) = model.get_inputs(), model.get_outputs()
    require(x.name == "obs" and x.shape == [1, 997] and x.type == "tensor(float)", "Input layout")
    require(y.name == "actions" and y.shape == [1, 29] and y.type == x.type, "Output layout")
    meta = model.get_modelmeta().custom_metadata_map
    require([f"{k}={meta[k]}" for k in META] == (ROOT/"meta.txt").read_text().splitlines(), "Metadata")
    errors = []
    for name, obs in inputs():
        (values,) = model.run(["actions"], {"obs": obs})
        require(values.dtype == np.float32 and values.shape == (1, 29), "Output type")
        reference = np.asarray(expected[name], dtype=np.float32)
        require(reference.shape == (29,), "Reference length")
        error = np.abs(values[0] - reference).max()
        require(error <= 1e-4, f"{path.name} {name} error {error}")
        errors.append(error)
    print(f"{path.name}: {len(errors)} probes, max absolute difference {max(errors):.3g}")


def check_sysid():
    sys.path.insert(0, str(ROOT.parents[1]))
    from tools import anchor_history, servo_physics, servo_rich

    t = np.arange(750, dtype=np.int64) * 2_000_000
    u = .03 * np.sin(t * 5e-9)
    feedback = u[:500].copy()
    _, history = anchor_history.calibrated_history(t, u, feedback)
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"):
        name = "right_" + joint
        cfg = json.loads((ROOT/"sysid"/(name+".json")).read_bytes())
        fir = history @ np.asarray(cfg["fir"]["taps"])
        require(np.isfinite(fir).all(), f"{name} history")
        result = servo_physics.predict(t, u, feedback, cfg["physics"])
        require(result.shape == t.shape and np.isfinite(result).all(), f"{name} physics")
        for branch in ("actuator", "residual"):
            values = servo_rich.predict(t, u, feedback, cfg, branch)
            require(values.shape == (len(t), 3) and np.isfinite(values).all(), f"{name} {branch}")
    print("PASS six right-leg joints, synthetic command and calibration prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sysid", action="store_true", help="Also check dynamics using the project tools")
    args = parser.parse_args()
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and sha256(path.read_bytes()).hexdigest() == digest, name)
    for stage in STAGES:
        evaluate(ROOT/(stage+".onnx"), manifest["models"][stage]["reference"])
    if args.sysid:
        check_sysid()
    print("PASS offline numerical checks only")


if __name__ == "__main__":
    main()
