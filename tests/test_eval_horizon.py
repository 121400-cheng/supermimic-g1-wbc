"""No native build, training data or historical results required."""

from collections import Counter
import sys
from types import SimpleNamespace

import pytest

from tools import eval_horizon as study


def test_frozen_regressions_and_matched_sensor_stress():
  previous, cases = study.lead.matrix(), study.matrix()
  assert len(cases) == len({c["case"] for c in cases}) == 40
  assert cases[:16] == [dict(c, split="regression") for c in previous if c["split"] == "holdout" and not c.get("stress")]
  old = previous + study.fusion.matrix() + study.step.matrix() + study.stride.matrix()
  new = cases[16:]
  assert all(c["split"] == "holdout" for c in new)
  assert not {c["course"] for c in new} & {c["course"] for c in old}
  assert not {c["seed"] for c in new} & {c["seed"] for c in old}
  assert Counter(c["scene"] for c in new) == dict(gap=15, stairs=6, flat=3)
  assert {(c["width_mm"], c["offset_mm"], c["speed_cm_s"]) for c in new if c["scene"] == "gap"} == {
    (200, 112, 79), (217, -47, 84), (243, 96, 77), (259, -155, 82), (275, 29, 80)}
  assert {(c["height_cm"], c["approach_cm"], c["tread_cm"], c["speed_cm_s"], c["duration_s"])
          for c in new if c["scene"] == "stairs"} == {(5, 107, 32, 57, 6.8), (8, 107, 32, 57, 6.8)}
  assert {c["speed_cm_s"] for c in new if c["scene"] == "flat"} == {73}
  for clean, combined, noise in zip(new[::3], new[1::3], new[2::3], strict=True):
    assert "stress" not in clean and "stress" not in combined
    assert clean["profile"] == "clean" and combined["profile"] == "combined"
    assert dict(clean, case=combined["case"], profile="combined", flags=combined["flags"]) == combined
    assert noise == dict(study.stride_noise.stressed(combined), stress=True,
                         case=combined["case"].removesuffix("_combined")+"_noise")
    for c in (clean, combined, noise):
      flags = c["flags"]
      assert flags[flags.index("--seed")+1] == str(c["seed"])
      assert ("--noise" in flags) == ("--occluded" in flags) == ("--dropout" in flags) == (c is noise)
      assert ("--play-mrad" in flags) == ("--passive-friction-fraction" in flags) == (c is not clean)


def test_disjoint_strata_and_within_seed_pairs():
  cases = study.matrix()
  servo = dict(joint_ticks=29, play_held=0, play_offset=0, friction_active=0, bypass=0, dissipation_j=0.)
  rows = []
  for actor in study.ACTORS:
    for c in cases:
      passed = actor == "horizon_s2" and c.get("stress", False) and c["scene"] == "gap"
      rows.append(dict(c, actor=actor, passed=passed, clean_pass=passed, wall=not passed, pit=False, drop=False,
                       no_contact=passed, stop=False, fall=not passed, servo=servo, max_lateral_m=.05,
                       both_first=False, both_summit=False))
  stats, pairs = study.aggregate(rows[::-1], cases)
  roles = ("base", "lead", "risk", "resid", "mpc", "riskresid", "riskmpc", "dynmpc", "horizon")
  assert set(stats) == {f"{arm}_s{i}" for i in (1, 2) for arm in roles}
  assert set(pairs) == {f"{x}_s{i}_vs_{y}_s{i}" for i in (1, 2) for n, x in enumerate(roles) for y in roles[:n]}
  assert len(pairs) == 72
  refs = [r for r in rows[::-1] if r["actor"] in study.BASES]
  assert study.aggregate(refs, cases) == study.lead.aggregate(refs, cases)
  part = stats["horizon_s2"]
  assert part["regression"]["count"] == 16 and part["holdout"]["count"] == 24
  assert part["gap_noise_holdout"]["clean_pass"] == part["gap_holdout"]["clean_pass"] == 5
  assert part["gap_combined_holdout"]["count"] == 5 and part["gap_combined_holdout"]["passed"] == 0
  assert part["stairs_noise_holdout"]["count"] == 2 and part["flat_noise_holdout"]["count"] == 1
  gained = [c["case"] for c in cases if c.get("stress") and c["scene"] == "gap"]
  assert pairs["horizon_s2_vs_lead_s2"]["gap_noise_holdout"]["clean_pass"]["gained"] == gained
  assert pairs["horizon_s2_vs_base_s2"]["gap_holdout"]["wall"]["lost"] == gained
  assert pairs["horizon_s1_vs_lead_s1"]["holdout"]["passed"] == dict(gained=[], lost=[])
  for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], actor="default_s1"), *rows[1:]]):
    with pytest.raises(ValueError):
      study.aggregate(bad, cases)


def test_actor_input_contract_preserves_step_control_fields(monkeypatch):
  ort = pytest.importorskip("onnxruntime")
  from cpp_deploy.verify_replay import CONFIG_KEYS

  inp = SimpleNamespace(name="obs", shape=[1, 997], type="tensor(float)")
  out = SimpleNamespace(name="actions", shape=[1, 29], type=inp.type)
  meta = {k: ",".join(map(str, range(29))) for k in ("joint_names", *CONFIG_KEYS)}
  session = SimpleNamespace(get_inputs=lambda: [inp], get_outputs=lambda: [out],
                            get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=meta))
  monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: session)
  expected = study.step.metadata("unused")
  assert study.metadata("unused", "base_s2") == expected
  with pytest.raises(ValueError, match="contract"):
    study.metadata("unused", "horizon_s2")
  inp.shape = [1, 999]
  for role in study.ROLES[1:]:
    assert study.metadata("unused", role+"_s2") == expected
  with pytest.raises(ValueError, match="contract"):
    study.metadata("unused", "base_s1")
  meta["joint_damping"] = ",".join(["nan"]*29)
  with pytest.raises(ValueError, match="metadata"):
    study.metadata("unused", "horizon_s2")


@pytest.mark.parametrize("actor", sorted(study.BASES))
def test_regression_requires_both_logs_and_full_score(monkeypatch, tmp_path, actor):
  monkeypatch.setattr(study, "SOURCE", tmp_path)
  folder = tmp_path/actor
  folder.mkdir()
  csv, servo = folder/"trial.csv", folder/"trial.servo.json"
  csv.write_bytes(b"trajectory")
  servo.write_bytes(b"activations")
  c = dict(case="trial", split="regression")

  def fake(name, case, log, report, *args):
    assert case["split"] == "holdout"
    return dict(case, actor=name, csv=f"{name}/{log.name}", servo_file=f"{name}/{report.name}",
                csv_sha256=study.sha(log), servo_sha256=study.sha(report), passed=True)

  monkeypatch.setattr(study.lead, "measure", fake)
  ref = dict(fake(actor, dict(c, split="holdout"), csv, servo), split="regression")
  refs = {(actor, "trial"): ref}
  row = study.measure(actor, c, csv, servo, {}, refs, "", False)
  assert row == dict(ref, prior_csv_sha256=ref["csv_sha256"], prior_servo_sha256=ref["servo_sha256"])
  assert "prior_csv_sha256" not in study.measure("horizon_s1", c, csv, servo, {}, {}, "", False)
  assert "prior_csv_sha256" not in study.measure(actor, dict(c, split="holdout"), csv, servo, {}, {}, "", False)
  with pytest.raises(ValueError, match="score"):
    study.measure(actor, c, csv, servo, {}, {(actor, "trial"): dict(ref, passed=False)}, "", False)
  for original in (csv, servo):
    changed = tmp_path/original.name
    changed.write_bytes(b"new output")
    with pytest.raises(ValueError, match="Reference mismatch"):
      study.measure(actor, c, changed if original == csv else csv, changed if original == servo else servo,
                    {}, refs, "", False)
  servo.write_bytes(b"corrupted source")
  with pytest.raises(ValueError, match="Content changed"):
    study.measure(actor, c, csv, servo, {}, refs, "", False)


def test_require_original_lead_binaries_and_reject_drift(monkeypatch, tmp_path):
  for module in ("onnxruntime", "mujoco"):
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(__version__="testing"))
  root, build = tmp_path/"eval", tmp_path/"build"
  root.mkdir()
  build.mkdir()
  for name in study.NATIVE:
    (build/name).write_bytes(b"new build")
  prior_hashes = {k: study.sha(build/k) for k in study.NATIVE}
  previous = dict(protocol=dict(mujoco="testing", ort="testing", hashes=prior_hashes))
  monkeypatch.setattr(study, "matrix", lambda: [dict(scene="flat", course="flat", split="holdout")])

  def scene(path, case):
    path.write_bytes(b"flat")
    return []

  monkeypatch.setattr(study.step, "new_scene", scene)
  doc = study.freeze(root, build, previous, False)
  assert all(doc["protocol"]["hashes"][n] == study.sha(build/n) for n in study.NATIVE)
  assert study.freeze(root, None, previous, True) == study.freeze(root, build, previous, True) == doc
  (build/study.NATIVE[0]).write_bytes(b"modified")
  with pytest.raises(ValueError, match="Content changed"):
    study.freeze(root, build, previous, True)
  with pytest.raises(ValueError, match="Content changed"):
    study.freeze(root, build, previous, False)
