"""Exercise controller integration with synthetic recurrent ONNX models under a virtual clock."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import rebound_clock as clock

ROOT = Path(__file__).resolve().parents[1]


def fixture(path, bias):
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    model = helper.make_model(helper.make_graph([
        helper.make_node("Gather", ["obs", "last"], ["prev"], axis=1),
        helper.make_node("Gather", ["obs", "joint"], ["q"], axis=1),
        helper.make_node("Add", ["prev", "q"], ["residual"]),
        helper.make_node("Add", ["residual", "bias"], ["actions"]),
    ], "feedback", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 999])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])], [
            numpy_helper.from_array(np.arange(901, 930, dtype=np.int64), name="last"),
            numpy_helper.from_array(np.arange(321, 350, dtype=np.int64), name="joint"),
            numpy_helper.from_array(np.array([bias], dtype=np.float32), name="bias"),
        ]), opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(model, dict(fusion_contract="step-edge-v1"))
    onnx.checker.check_model(model)
    onnx.save(model, path)


@pytest.mark.skipif(not shutil.which("g++") or sys.platform != "linux", reason="Linux C++20 and ORT wheel")
def test_recurrent_onnx_admission_damping_and_logs(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    libs = sorted((Path(ort.__file__).parent/"capi").glob("libonnxruntime.so*"))
    if not libs:
        pytest.skip("ORT wheel does not ship a standalone runtime")
    (tmp_path/"libonnxruntime.so.1").symlink_to(libs[0])
    fixture(tmp_path/"primary.onnx", 1)
    fixture(tmp_path/"fallback.onnx", 10)
    exe = tmp_path/"loop"
    subprocess.run(["g++", "-std=c++20", "-pthread", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Wpedantic", "-Werror", "-I", ROOT/"cpp_deploy/include",
                    ROOT/"tools/rebound_rt/loop_test.cpp", ROOT/"cpp_deploy/src/g1_realtime_controller.cpp",
                    libs[0], "-Wl,-rpath,$ORIGIN", "-o", exe], check=True, timeout=120)
    subprocess.run([exe], cwd=tmp_path, check=True, timeout=30)

    def rows(name):
        with (tmp_path/name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    ages, busy = rows("ages.csv"), rows("busy.csv")
    assert len(ages) == 60 and len(busy) == 30
    for events in (ages, busy):
        for tick, r in enumerate(events):
            assert int(r["now_us"]) == tick*2000
            assert sum(int(r[k]) for k in ("adopted", "held", "waiting", "stop")) == 1
            assert not int(r["adopted"]) or int(r["age_us"]) <= 20000
            assert int(r["age_us"]) < 60000
    assert ages[16]["age_us"] == "20000"
    assert ages[26]["timeout"] == ages[27]["discarded"] == "1"
    assert ages[30]["fallback"] == ages[32]["using_fallback"] == "1"
    assert ages[56]["stop"] == ages[56]["fault"] == "1"
    assert busy[20]["busy"] == busy[26]["deferred"] == "1"
    assert busy[26]["slot"] == "3" and busy[26]["source_us"] == "40000"
    assert busy[27]["age_us"] == "14000"
    for name, n, sensor in (("busy", 30, 0), ("ages", 57, 8)):
        # Validation ends at the first stop, like the closed-loop simulator.
        costs = [tuple(map(int, s.split())) for s in (tmp_path/(name+".txt")).read_text().splitlines()]
        oracle = clock.timeline(n, sensor, costs)
        for field, expected in oracle.items():
            assert [int(r[field]) for r in rows(name+".csv")[:n]] == expected.tolist()
