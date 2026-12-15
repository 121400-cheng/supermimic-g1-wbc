"""Receiver cutoff, policy-age denominator and exact prefix checks."""
import numpy as np
import pytest

from tools import rebound_receiver as receiver


def test_only_source_timeout_changes():
    original = dict(flags=["--source-timeout-ms", "120", "--send-timeout-ms", "60"])
    changed = receiver.change(original)
    assert original["flags"][1] == "120"
    assert changed["flags"] == ["--source-timeout-ms", "58", "--send-timeout-ms", "60"]
    with pytest.raises(ValueError):
        receiver.change(changed)


def test_age_excludes_startup_and_damping():
    seq = np.array([0, 1, 1, 1])
    age = np.array([0, 58000, 60000, 62000])
    stop = np.array([0, 0, 0, 1])
    stats = receiver.exposure(seq, age, stop, stop)
    assert stats["active_ticks"] == 2 and stats["over_age_ticks"] == 1
    assert stats["max_applied_us"] == 60000 and stats["first_over_age_tick"] == 2
    assert stats["stop"] and stats["receiver_stop"]
    with pytest.raises(ValueError):
        receiver.exposure(seq, age, np.roll(stop, -1), stop)


def test_exact_pre_intervention_state_and_sensor_history(tmp_path):
    left, right = tmp_path/"a", tmp_path/"b"
    paths = dict(csv="plant", diag="diagnostics", pose="pose")
    before = dict(first_over_age_tick=1, receiver_stop=False)
    after = dict(over_age_ticks=0, ticks=2, receiver_stop=True, link="source_timeout")
    for folder in (left, right):
        folder.mkdir()
        (folder/"plant").write_bytes(b"t\n1\n2\n")
        (folder/"diagnostics").write_bytes(b"t\n1\n2\n")
        (folder/"pose").write_bytes(bytes(3*receiver.POSE))
    (right/"plant").write_bytes(b"t\n1\n3\n")
    assert receiver.match(before, after, paths, paths, left, right) == 1
    (right/"diagnostics").write_bytes(b"t\n1\n3\n")
    with pytest.raises(ValueError, match="prefix"):
        receiver.match(before, after, paths, paths, left, right)
