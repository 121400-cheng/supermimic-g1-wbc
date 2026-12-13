"""Frozen evaluation checks using only lightweight synthetic data."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

from tools import eval_ascent as ev


def test_fixed_split_and_profiles():
  cases = ev.matrix()
  assert len(cases) == len({c["case"] for c in cases}) == 48
  assert len({c["course"] for c in cases}) == 12
  stairs = [c for c in cases if c["scene"] == "stairs"]
  assert Counter((c["height_cm"], c["lag_ms"]) for c in stairs) == {
    (h, delay): 8 for h in (5, 8) for delay in (0, 16)}
  assert {c["approach_cm"] for c in stairs} == {88, 98, 112, 122}
  assert {c["speed_cm_s"] for c in stairs} == {47, 63}
  for c in stairs:
    assert c["tread_cm"] == 33
    assert c["flags"] == ["--imu-heading", "--sensor-ms", str(c["lag_ms"] // 2),
                          "--actuator-ms", str(c["lag_ms"] // 2)]
  regression = [c for c in cases if c["scene"] != "stairs"]
  assert Counter(c["profile"] for c in regression) == {"clean": 4, "delay": 4, "missing": 8}
  for c in regression:
    assert {"--feedback", "--masked-scan"} <= set(c["flags"])
    assert ("--occluded" in c["flags"]) == (c["profile"] == "missing")


def test_pairs_do_not_cancel_or_depend_on_row_order():
  cases = ev.matrix()[:2]
  rows = [dict(actor=actor, case=c["case"], passed=passed, both_summit=True, both_first=True,
               fall=not passed, stop=False, max_lateral_m=0.1 if passed else 0.3)
          for actor in ("initial", "new")
          for i, c in enumerate(cases) for passed in [(actor == "initial") == (i == 0)]]
  stats, paired = ev.aggregate(rows[::-1], cases)
  assert stats["new"]["stairs"]["passed"] == stats["initial"]["stairs"]["passed"] == 1
  assert paired["new"]["stairs"]["passed"] == {
    "false_to_true": [cases[1]["case"]], "true_to_false": [cases[0]["case"]]}
  assert paired["new"]["stairs"]["mean_max_lateral_delta_m"] == pytest.approx(0)
  with pytest.raises(ValueError, match="Duplicate"):
    ev.aggregate(rows + [rows[0]], cases)
  with pytest.raises(ValueError, match="Incomplete"):
    ev.aggregate(rows[1:], cases)


def test_scene_copy_and_frozen_binary_guard(tmp_path, monkeypatch):
  import onnxruntime as ort

  monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(__version__="test"))
  source, copy = tmp_path / "original", tmp_path / "copied"
  source.mkdir()
  copy.mkdir()
  binary, lib = tmp_path / "g1_cpp_sim", tmp_path / "libg1_controller.so"
  binary.write_bytes(b"sim")
  lib.write_bytes(b"controller")
  hashes = {p.name: ev.stairs.sha(p) for p in (
    Path(ev.__file__), Path(ev.stairs.__file__), Path(ev.run_sil.__file__),
    Path(ev.gap_diagnostics.__file__), binary, lib)}
  scenes = {}
  for key in {c["course"] for c in ev.matrix()}:
    path = source / f"{key}.mjb"
    path.write_bytes(key.encode())
    scenes[key] = dict(sha256=ev.stairs.sha(path), gaps_m=[])
  manifest = dict(protocol=dict(schema=1, pelvis_m=0.73, cases=ev.matrix(), hashes=hashes,
                                mujoco="test", ort=ort.__version__), scenes=scenes)
  ev.dump(source / "matrix.json", manifest)
  assert ev.freeze(tmp_path, copy, source) == manifest
  assert ev.freeze(tmp_path, copy, None) == manifest
  lib.write_bytes(b"new controller")
  with pytest.raises(ValueError, match="Frozen cases"):
    ev.freeze(tmp_path, copy, None)
  lib.write_bytes(b"controller")
  (copy / "flat.mjb").write_bytes(b"changed")
  with pytest.raises(ValueError, match="Content changed"):
    ev.freeze(tmp_path, copy, None)


@pytest.mark.parametrize("crossed,wall,passed,clean", [
  (False, False, False, False), (True, True, True, False), (True, False, True, True)])
def test_contact_free_is_distinct_from_completion(tmp_path, crossed, wall, passed, clean):
  case = next(c for c in ev.matrix() if c["scene"] == "gap")
  n = 3500
  keys = ["t", "survived", "stop", "y", "vx_heading", "trailing_ankle_x", "x", "yaw", "peak_ratio",
          "saturated", "policy_seq", "sensor_age_us", "action_age_us", "scan_age_us", "applied_age_us",
          "h_rel", "pelvis_tilt_deg", "torso_tilt_deg", *ev.gap_diagnostics.FAIL_FLAGS,
          *(f"{s}_{k}" for s in ev.gap_diagnostics.SIDES for k in ev.gap_diagnostics.FOOT_FIELDS)]
  data = {key: np.zeros(n) for key in keys}
  data["t"] = np.arange(1, n + 1) / 500
  data["survived"][:] = 1
  data["vx_heading"][:] = 0.8
  data["x"][:] = data["trailing_ankle_x"][:] = 5 if crossed else 0.1
  data["left_wall"][2000] = wall
  csv = tmp_path / "gap.csv"
  np.savetxt(csv, np.column_stack(list(data.values())), header=",".join(keys),
             delimiter=",", comments="", fmt="%.8g")
  row = ev.score(csv, case, [(1.0, 1.25), (2.5, 2.79)])
  assert row["passed"] == passed and row["clean_pass"] == clean
  assert row["wall"] == wall and row["no_contact"] != wall


def test_batch_append_verifies_rows_and_refuses_changed_models(tmp_path, monkeypatch):
  out, models = tmp_path / "report", tmp_path / "weights"
  cases = ev.matrix()[:2]
  manifest = dict(protocol=dict(cases=cases), scenes={c["course"]: dict(gaps_m=[]) for c in cases})
  calls = []

  def freeze(build, output, reuse):
    ev.dump(output / "matrix.json", manifest)
    return manifest

  def simulate(args, **kwargs):
    calls.append(args[2])
    Path(args[9]).write_text("telemetry")
    return SimpleNamespace(returncode=0, stdout="sim")

  monkeypatch.setattr(ev, "freeze", freeze)
  monkeypatch.setattr(ev, "metadata", lambda path: b"metadata")
  monkeypatch.setattr(ev.subprocess, "run", simulate)
  monkeypatch.setattr(ev, "score", lambda *args: dict(passed=False, both_summit=False,
                      both_first=True, fall=False, stop=False, max_lateral_m=0.2))
  args = SimpleNamespace(output_dir=out, models_root=models, build_dir=tmp_path, reuse_scenes=None,
                         actors=["initial"], jobs=1)
  for name in ("initial", "ascent_s1"):
    (models / name).mkdir(parents=True)
    (models / name / "perceptive.onnx").write_bytes(name.encode())
  ev.run(args)
  args.actors = ["ascent_s1", "initial"]
  ev.run(args)
  report = json.loads((out / "summary.json").read_text())
  assert len(calls) == len(report["episodes"]) == 4
  assert report["stats"]["ascent_s1"]["stairs"]["both_first"] == 2
  (models / "initial/perceptive.onnx").write_bytes(b"changed")
  with pytest.raises(ValueError, match="Changed weights"):
    ev.run(args)
  (out / report["episodes"][0]["csv"]).write_text("modified")
  with pytest.raises(ValueError, match="Content changed"):
    ev.run(args)
