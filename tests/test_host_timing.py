"""Analysis invariants for the offline host-clock probe. No native build needed."""

import json

import pytest

from tools import host_timing as timing


def run(start=0):
  rows = []
  for k in range(21):
    now = start + k * 2000
    seq = int(k >= 1) + int(k >= 12)
    motor = int(k >= 5) + int(k >= 16)
    rows.append(dict(k=k, now_us=now, sample_us=max(start, now-8000), scan_us=start,
                     policy_seq=seq, applied_seq=motor, source_us=start + (12000 if motor == 2 else 0),
                     sent_us=max(start, now-8000), rx_us=now+2, write_us=now+4, finish_us=now+80,
                     late_us=3, stop=int(k == 20), survived=1, x=0, y=0))
  calls = [dict(seq=1, enter_us=start+10, returned_us=start+990, ort_us=978, idle_ort_us=870),
           dict(seq=2, enter_us=start+20010, returned_us=start+22400, ort_us=2388, idle_ort_us=1990)]
  return rows, calls


def test_nearest_rank_strict_tail_counts():
  values = timing.distribution([2000, 2001, 20000, 60000, 60001])
  assert values == dict(n=5, max=60001, p50=20000, p95=60001, p99=60001,
                        gt_2000=4, gt_20000=2, gt_60000=1)
  assert timing.distribution([]) == {"n": 0}
  with pytest.raises(ValueError, match="Bad time"):
    timing.distribution([1, float("nan")])


def test_first_motor_adoption_does_not_include_holds_or_stop():
  report = timing.probe_summary([run(0), run(10_000_000)])
  assert report["ticks_to_adoption"] == {1: 2, 2: 2}
  assert report["ticks_to_motor_write"] == {5: 2, 6: 2}
  assert report["source_to_first_write"]["n"] == 4
  assert report["source_to_first_write"]["p50"] == 10004
  assert report["source_to_first_write"]["max"] == 20004
  assert report["age_at_write_including_held"]["n"] == 30
  assert report["ort_idle_50hz"]["gt_2000"] == 0
  assert report["ort_with_physics"]["gt_2000"] == 2
  assert report["episodes"][0]["stop"]


def test_reordered_or_noncausal_commands_rejected():
  rows, calls = run()
  rows[17]["applied_seq"] = 1
  with pytest.raises(ValueError, match="Invalid sequence"):
    timing.probe_summary([(rows, calls)])
  rows, calls = run()
  calls[0]["returned_us"] = rows[1]["rx_us"] + 1
  with pytest.raises(ValueError, match="Non-causal command"):
    timing.probe_summary([(rows, calls)])
  rows, calls = run()
  rows[5]["source_us"] += 1
  with pytest.raises(ValueError, match="Unmatched inference"):
    timing.probe_summary([(rows, calls)])


def test_virtual_replay_checks_age_and_positions():
  rows, _ = run()
  native = [dict(t=(r["k"]+1)/500, policy_seq=r["policy_seq"], applied_seq=r["applied_seq"],
                 stop=r["stop"], survived=1, sensor_age_us=r["now_us"]-r["sample_us"],
                 scan_age_us=r["now_us"]-r["scan_us"], applied_age_us=r["rx_us"]-r["source_us"],
                 x=0, y=0) for r in rows]
  assert timing.virtual_parity(rows, native) == 0
  native[7]["x"] = 0.1
  with pytest.raises(ValueError, match="trajectory"):
    timing.virtual_parity(rows, native)
  native[7].update(x=0, scan_age_us=9999)
  with pytest.raises(ValueError, match="Observation age"):
    timing.virtual_parity(rows, native)


def test_recomputing_report_checks_raw_hashes(tmp_path):
  raw = tmp_path / "clean.0.native.csv"
  raw.write_text("recorded")
  (tmp_path / "manifest.json").write_text(json.dumps({"raw": {raw.name: timing.digest(raw)}}))
  raw.write_text("changed")
  with pytest.raises(ValueError, match="Raw data changed"):
    timing.summarize(tmp_path)


def test_watchdog_clock_is_bracketed_by_two_readings():
  rows, _ = run(100_000)
  rows[-2]["source_us"] = 80001
  rows[-1]["policy_seq"] = 5
  calls = [{}] * 5 + [dict(enter_us=100_000, returned_us=175_999)]
  checked = timing.stall_summary(rows, calls)
  assert checked["age_of_action_5_before_step_us"] == 59999
  assert checked["age_of_action_5_after_step_us"] == 60001
  rows[-2]["source_us"] = 80002
  with pytest.raises(ValueError, match="Expected stale action"):
    timing.stall_summary(rows, calls)
