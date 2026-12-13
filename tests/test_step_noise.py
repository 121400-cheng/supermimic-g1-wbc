"""Synthetic Step stress timelines, correction gates and paired comparisons."""

import numpy as np
import pytest

from tools import step_noise as stress


def test_stress_design_and_clock():
  assert len(stress.CASES) == 8
  for c in stress.CASES:
    assert c["split"] == "holdout" and c["profile"] == "combined"
    flags = stress.noise.stressed(c)["flags"]
    assert all(flags.count(key) == 1 for key in stress.noise.EXTRA)
  pytest.importorskip("torch")
  pytest.importorskip("onnx")
  frames = np.zeros(24, dtype=stress.noise.run_sil.TRACE)
  k = np.arange(len(frames))
  frames["now_us"] = k*2000
  frames["timestamp_us"] = np.maximum(0, k-4)*2000
  frames["scan_timestamp_us"] = k//10*20000
  frames["scan"][10:20] = -.5
  default = np.zeros(29, np.float32)
  obs, decisions = stress.observed(frames, default)
  assert obs.shape == (3, 997) and np.array_equal(obs[:, 934:], decisions["scan"])
  frames["scan"][19, 1] = -.4
  with pytest.raises(ValueError, match="held scan"):
    stress.observed(frames, default)
  frames["timestamp_us"][7] = 0
  with pytest.raises(ValueError, match="sensor clock"):
    stress.observed(frames, default)


def test_corrected_action_on_same_history_and_off_gate():
  torch = pytest.importorskip("torch")
  import step_policy
  obs = np.zeros((2, 997), dtype=np.float32)
  obs[:, 930:934] = [.8, 0., 0., .73]
  obs[1, 934:].reshape(7, 9)[:, 2:4] = -.50
  phase = torch.tensor([.08, .01, .23, .03, .06, .25]).repeat(2, 2, 1)
  x = torch.from_numpy(obs)
  _, lift, reach = step_policy.corrections(phase, x[:, 934:], x[:, 930:934], .125, .065)
  delta = step_policy.leg_delta(lift, reach).numpy()
  ref = np.full((2, 29), .2, dtype=np.float32)
  default, scale = np.zeros(29, np.float32), np.ones(29, np.float32)
  decisions = dict(raw_action=ref+delta, q_des=ref+delta)
  result = stress.corrections(obs, decisions, default, scale, ref, lambda _: phase, .125, .065)
  assert result["active_frames"] == result["lift_frames"] == result["reach_frames"] == 1
  assert result["max_deployed_delta_rad"] < .1401
  assert result["max_deployed_delta_error_rad"] < 1e-6
  decisions["q_des"][0, 3] += .02
  with pytest.raises(ValueError, match="mismatch"):
    stress.corrections(obs, decisions, default, scale, ref, lambda _: phase, .125, .065)


def test_pairing_preserves_non_gap_triggers_and_disagreement():
  rows = []
  for name in stress.ev.ACTORS:
    for c in stress.CASES:
      bad = name == "step_s2" and c["scene"] == "flat"
      ref = dict(passed=True, fall=False, stop=False, drop=False, wall=False, pit=False, clean_pass=True)
      labels = dict(ref, passed=not bad, fall=bad)
      actions = dict(frames=10, gate_frames=int(bad), active_frames=int(bad), lift_frames=0, reach_frames=int(bad),
                     target_frames=int(bad), gate_switches=0, max_onnx_error=0., max_target_error_rad=0.,
                     max_deployed_delta_error_rad=0., max_delta_rad=.01, max_deployed_delta_rad=.01, max_step_rad=.2)
      rows.append(dict(c, **labels, actor=name, reference=ref, actions=actions,
                       csv_sha256="changed" if bad else name[-2:]))
  stats = stress.summarize(rows[::-1])
  assert stats["step_s2"]["nongap_same_csv_as_base"] == 2
  assert stats["step_s2"]["nongap_actions"]["active_frames"] == 1
  assert stats["step_s2"]["gap"]["passed"]["degraded"] == 5
  assert len(stats["step_s2"]["all"]["fall"]["gained"]) == 1
  assert stats["step_s1"]["nongap_same_csv_as_base"] == 3
  with pytest.raises(ValueError, match="duplicate"):
    stress.summarize(rows[:-1]+rows[:1])
