"""Exercise the actual 999-float controller ABI in CI without trained weights or a build-time download."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from fusion_policy import CONTRACT
from tools.verify_fusion_replay import CONFIG_KEYS, sha, verify


def fixture(folder):
    # Include the newest joint velocities, both edge values and a previous action.
    # This is a synthetic test signal. No plant or hardware is connected.
    picks = np.array([*range(614, 640), 929, 997, 998], dtype=np.int64)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["obs", "pick"], ["actions"], axis=1)], "fusion_packet_test",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 999])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
        [numpy_helper.from_array(picks, name="pick")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    props = {k: ",".join([str(v)]*29) for k, v in zip(CONFIG_KEYS, (0, .0625, 50, 2), strict=True)}
    helper.set_model_props(model, dict(props, fusion_contract=CONTRACT))
    onnx.checker.check_model(model)
    path = folder/"synthetic.onnx"
    onnx.save(model, path)
    data = dict(sha256=sha(path), reference_sha256=sha(Path("fusion_policy.py")),
                header_sha256=sha(Path("cpp_deploy/include/edge_history.hpp")))
    (folder/"manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build_cpp/g1_replay"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = verify(args.binary, fixture(Path(tmp)))
        print(f"Verified {result['packets']} synthetic policy packets, reset and invalid metadata checks.")
