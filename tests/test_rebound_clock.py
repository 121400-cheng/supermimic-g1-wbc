"""Independent deadline and command-transport reconstruction, including truncated episodes."""
import numpy as np
import pytest

from tools import rebound_clock as clock

MS = 1_000_000


def test_deadline_boundary_and_transport_age():
    events = clock.timeline(45, 8, [(12*MS, 2*MS), (12*MS+1, 2*MS)] + [(12*MS, 2*MS)]*3)
    plant = clock.transport(events, 8)
    assert events["timeout"].nonzero()[0].tolist() == [16]
    assert events["discarded"].nonzero()[0].tolist() == [17]
    assert events["fallback"].nonzero()[0].tolist() == [20, 30, 40]
    assert plant["applied_seq"][24:26].tolist() == [1, 3]
    assert plant["applied_age_us"][24:26].tolist() == [48000, 18000]
    summary = clock.aggregate([clock.measures(events, plant, True)])
    assert summary["late_including_input"] == 1 and summary["over_20ms"] == 0
    assert summary["additional_sensor_late"] == 1 and summary["additional_queue_late"] == 0
    assert summary["applied_ticks"] == 35
    assert summary["first_applied_ms"]["n"] == 3
    assert summary["admission_ms"]["n"] == 4


def test_stopping_does_not_resurrect_pending_commands():
    costs = [(MS, MS)] + [(80*MS, 80*MS)]*4
    events = clock.timeline(31, 0, costs)
    plant = clock.transport(events, 8)
    assert plant["applied_seq"][-2:].tolist() == [1, 0]
    assert plant["applied_age_us"][-2:].tolist() == [58000, 0]
    assert plant["packet_seq"][-2:].tolist() == [26, 31]
    assert events["stop"][-1] == 1
    with pytest.raises(ValueError, match="continued"):
        clock.timeline(32, 0, costs)
    with pytest.raises(ValueError, match="Missing service"):
        clock.timeline(11, 0, [(MS, MS)])


def test_zero_time_baseline_and_changed_log(tmp_path):
    t = clock.timeline(87, 8)
    plant = clock.transport(t, 8)
    s = clock.aggregate([clock.measures(t, plant, False)])
    assert s["posted"] == s["adopted"] == 9
    assert s["service_ms"]["p99_ms"] is None
    assert s["first_applied_ms"]["p99_ms"] == 16
    path = tmp_path/"plant.csv"
    raw = np.column_stack(list(plant.values()))
    np.savetxt(path, raw, fmt="%d", delimiter=",", header=",".join(plant), comments="")
    clock.compare(path, plant)
    raw[5, 1] += 1
    np.savetxt(path, raw, fmt="%d", delimiter=",", header=",".join(plant), comments="")
    with pytest.raises(ValueError, match="tick 5 applied_seq"):
        clock.compare(path, plant)


def test_deferred_recovery_and_full_fifty_slot_cooldown():
    costs = [(2*MS, MS), (31*MS, MS)]+[(MS, MS)]*52
    t = clock.timeline(540, 0, costs)
    assert t["deferred"][26] == 1
    assert t["source_us"][26] == 40000
    assert t["fallback"].sum() == 50
    assert t["using_fallback"][520:522].tolist() == [1, 0]
    assert t["adopted"].sum() == 53


def test_queue_miss_and_late_service_are_distinct():
    t = clock.timeline(29, 0, [(2*MS, 2*MS), (31*MS, MS), (MS, 9*MS)])
    counts, _ = clock.measures(t, clock.transport(t, 0), True)
    assert counts["over_20ms"] == counts["additional_queue_late"] == 1
    assert counts["late_including_input"] == 2
    # The last deferred request expires beyond the observed episode.
    assert counts["timeout"] == 1
