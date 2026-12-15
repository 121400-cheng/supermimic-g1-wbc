"""Clock alignment, event denominators and fallback exclusion for the contact monitor."""
import numpy as np
import pytest

from tools import rebound_detection as detection


def trial():
    n = 42
    log = {k: np.zeros(n) for k in detection.LOG}
    d = {k: np.zeros(n) for k in detection.DIAG+detection.SCORES}
    t = np.arange(n)
    log["t"] = (t+1)/500.
    d["tick"] = t
    d["now_us"] = 2000*t
    d["sensor_us"] = np.maximum(0, 2000*t-8000)
    dispatch = np.array([0, 12, 20, 30, 40])
    d["posted"][dispatch] = 1
    d["slot"][dispatch] = np.arange(1, 6)
    d["source_us"][dispatch] = d["sensor_us"][::10]
    d["deferred"][12] = 1
    d["fallback"][20] = 1
    d["using_fallback"][21:31] = 1
    for seq, when in enumerate([1, 14, 21, 31], 1):
        d["adopted"][when] = 1
        d["seq"][when:] = seq
        log["applied_seq"][when+2:] = seq
    # The first virtual sensor stamp (0) is unlabeled. The last submission is never adopted.
    d["wall_l"][[0, 12, 40]] = [.95, .65, .7]
    log["left_wall"][9] = 1
    log["right_wall"][19] = 1  # only the fallback packet saw this 50 Hz sample
    d["peak"][12] = .025
    return log, d, n


def test_alignment_handles_all_subpolicy_phases():
    bits = np.random.default_rng(892).integers(0, 2, (272, 2, 3))
    y = detection.dense_labels(bits)
    assert (y[0] == -1).all()
    np.testing.assert_array_equal(y[10::10], detection.fit.labels(bits))
    for t in range(1, len(y)):
        for side in range(2):
            support, wall, pit = bits[t-1, side]
            release = bits[max(0, t-21):t-1, side, 1].any()
            assert y[t, side] == (3 if pit else 2 if wall else 4 if release else int(support))


def test_primary_posts_only_and_late_adoption():
    episode = detection.episode(*trial())
    stats = detection.summarize([episode])
    assert (stats["posted"], stats["fallback"], stats["scored"], stats["deferred"]) == (5, 1, 3, 1)
    assert (stats["tp"], stats["fp"], stats["fn"], stats["tn"]) == (1, 1, 0, 4)
    assert stats["active"] == 1 and stats["active_window"]["tp"] == 1
    assert stats["events"]["total"] == stats["events"]["with_decision"] == 2
    assert stats["events"]["with_primary"] == stats["events"]["hit"] == 1
    assert stats["events"]["median_delay_ms"] == 0
    assert stats["events"]["adopted"]["hit"] == stats["events"]["applied"]["hit"] == 0
    assert stats["at"]["posted"]["triggers_on_release"] == 1
    assert stats["at"]["sensor"]["tp"] == stats["at"]["posted"]["tp"] == 0
    assert stats["at"]["adopted"]["foot_slots"] == 4
    assert stats["at"]["applied"]["foot_slots"] == 4


@pytest.mark.parametrize("key,tick,value", [("source_us", 12, 24000), ("wall_l", 20, .1), ("peak", 20, .01),
                                            ("slot", 12, 4), ("adopted", 2, 1), ("deferred", 12, 0)])
def test_invalid_tokens_and_fallback_scores_rejected(key, tick, value):
    log, d, n = trial()
    d[key][tick] = value
    with pytest.raises(ValueError):
        detection.episode(log, d, n)


def test_unobservable_impacts_and_empty_groups_do_not_invent_accuracy():
    log, d, n = trial()
    log["left_wall"][:] = log["right_wall"][:] = d["wall_l"][:] = d["peak"][:] = 0
    log["left_wall"][5] = 1
    stats = detection.summarize([detection.episode(log, d, n)])
    assert stats["events"]["total"] == 1 and not stats["events"]["with_decision"]
    assert stats["events"]["median_delay_ms"] is None
    assert stats["precision"] is stats["recall"] is None
    assert stats["active_window"]["foot_slots"] == 0
