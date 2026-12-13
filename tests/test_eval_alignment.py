"""Offline checks for the alignment matrix, virtual-clock ages and append protocol."""
from collections import Counter
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from tools import eval_alignment as a


def test_frozen_case_coverage_and_isolation():
  rows = a.matrix()
  assert len({c["case"] for c in rows}) == len(rows) == 60
  assert Counter(c["scene"] for c in rows) == {"flat": 8, "gap": 8, "stairs": 44}
  stairs = [c for c in rows if c["scene"] == "stairs"]
  assert {c["height_cm"] for c in stairs} == {5, 8}
  assert {c["approach_cm"] for c in stairs} == {93, 117}
  assert {c["speed_cm_s"] for c in stairs} == {51, 59}
  assert all(("--feedback" in c["flags"]) == (c["scene"] != "stairs") for c in rows)
  for c in rows:
    group = [r for r in rows if r["course"] == c["course"] and r["speed_cm_s"] == c["speed_cm_s"]]
    assert {r["seed"] for r in group} == {c["seed"]}
    assert {"clean", "fixed", "jitter"} <= {r["profile"] for r in group}
  actual = {k: {key for key, value in asdict(p).items() if value != getattr(a.FIXED, key)}
            for k, p in a.PROFILES.items()}
  assert actual == {"clean": {"sensor_ms", "actuator_ms"}, "fixed": set(), "jitter": {"jitter_ms"},
                    "burst": {"drop_at_ms", "drop_ms"}, "noise": {"noise"}, "bias": {"bias"},
                    "hold": {"scan_period_ms"}, "motor": {"motor_tau_ms"}}


def fixed_log():
  # Two independent 8 ms delays. Source sample timestamps are 0, 12, 32 ms.
  ticks = np.arange(30)
  source = np.repeat([0, 12, 32], 10)
  rx_source = np.r_[np.zeros(4), source[:-4]]
  return dict(stop=np.zeros(30), dropped=np.zeros(30), rejected=np.zeros(30),
              packet_seq=np.r_[np.zeros(4), np.arange(1, 27)], policy_seq=ticks // 10 + 1,
              applied_seq=np.repeat([0, 1, 2, 3], [4, 10, 10, 6]),
              sensor_age_us=np.minimum(ticks, 4) * 2000, scan_age_us=ticks % 10 * 2000,
              action_age_us=(2 * ticks - source) * 1000, send_age_us=np.minimum(ticks, 4) * 2000,
              applied_age_us=np.where(ticks < 4, 0, (2 * ticks - rx_source) * 1000))


def test_ages_include_sample_hold_and_transport():
  data = fixed_log()
  metrics = a.timing(data, a.FIXED)
  assert metrics["action_ms"]["max"] == 26 and metrics["applied_ms"]["max"] == 34
  assert metrics["send_ms"]["mean"] == 8 and metrics["scan_ms"]["max"] == 18
  data["scan_age_us"] = np.arange(30) % 20 * 2000
  assert a.timing(data, a.PROFILES["hold"])["scan_ms"]["max"] == 38


@pytest.mark.parametrize("key", ["packet_seq", "policy_seq", "applied_seq", "sensor_age_us", "action_age_us",
                                 "scan_age_us", "applied_age_us", "send_age_us", "dropped"])
def test_reject_corrupted_timeline(key):
  data = fixed_log()
  data[key][14] += 12
  with pytest.raises(ValueError):
    a.timing(data, a.FIXED)


def test_append_idempotence_and_changed_checkpoint(tmp_path, monkeypatch):
  out = tmp_path / "eval"
  out.mkdir()
  cases = [next(c for c in a.matrix() if c["scene"] == scene) for scene in ("stairs", "flat", "gap")]
  doc = {"protocol": {"cases": cases}, "scenes": {c["course"]: {"gaps_m": []} for c in cases}}
  a.eval_ascent.dump(out / "matrix.json", doc)
  monkeypatch.setattr(a, "freeze", lambda *args: doc)
  monkeypatch.setattr(a.eval_ascent, "metadata", lambda _: b"metadata")
  monkeypatch.setattr(a.eval_ascent, "score", lambda path, *args: dict(
      passed="timed" in path.parent.name, fall=False, stop=False, max_lateral_m=.1,
      clean_pass=False, wall=True, pit=False, both_first=True, both_summit=False))
  monkeypatch.setattr(a, "read_timing", lambda *_: {})

  def simulate(command, **kwargs):
    command[9].write_text("record")
    return SimpleNamespace(returncode=0, stdout="ok")
  monkeypatch.setattr(a.subprocess, "run", simulate)
  base = tmp_path / "base.onnx"
  timed = tmp_path / "timed.onnx"
  base.write_bytes(b"baseline")
  timed.write_bytes(b"timed")
  for label, model in (("baseline_s1", base), ("timed_s1", timed), ("timed_s1", timed)):
    a.run(tmp_path, out, {label: model}, 1)
  path = out / "summary.json"
  before = path.read_bytes()
  data = json.loads(before)
  assert len(data["episodes"]) == 6 and data["complete"]
  assert data["paired"]["timed_s1_vs_baseline_s1"]["flat"]["passed"]["gained"] == [cases[1]["case"]]
  with pytest.raises(ValueError):
    a.run(tmp_path, out, {"timed_s1": base}, 1)
  base.write_bytes(b"changed original")
  with pytest.raises(ValueError):
    a.run(tmp_path, out, {"control_s1": timed}, 1)
  assert before == path.read_bytes() and not (out / "control_s1").exists()


@pytest.mark.parametrize("bad", [["../model=x"], ["x="], ["x=a", "x=b"]])
def test_model_names(bad):
  with pytest.raises(ValueError):
    a.parse_models(bad)
