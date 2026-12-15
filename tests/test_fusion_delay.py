"""Scan FIFO and pairing checks without archived data or native binaries."""

import numpy as np
import pytest

from tools import fusion_delay as probe


def test_only_scan_timing_changes_in_the_extra_combined_cases():
    refs, cases = probe.matrix()
    assert len(refs) == 5 and len(cases) * len(probe.ACTORS) == 40
    assert len({c["case"] for c in refs + cases}) == 15
    for ref, repeat, lag in zip(refs, cases[::2], cases[1::2], strict=True):
        assert ref["scene"] == "gap" and ref["profile"] == "combined" and ref["split"] == "holdout"
        assert not {"--noise", "--dropout", "--occluded"} & set(ref["flags"])
        for variant, key in ((repeat, "--scan-period-ms"), (lag, "--scan-ms")):
            flags = ref["flags"].copy()
            flags[flags.index(key)+1] = "40"
            assert variant == dict(ref, flags=flags, schedule=variant["schedule"], split="probe",
                                   case=ref["case"]+"_"+variant["schedule"])


def trace_with_stamps(stamps):
    trace = np.zeros(len(stamps), dtype=probe.TRACE)
    trace["now_us"] = np.arange(len(trace)) * 2000
    trace["scan_timestamp_us"] = stamps
    return trace


def test_half_rate_observations_preserve_the_full_payload():
    trace = trace_with_stamps(np.repeat([0, 40_000, 80_000], 20))
    trace["scan"][:, 1] = np.repeat([.1, .2, .3], 20)
    age = np.tile(np.arange(20) * 2000, 3)
    assert probe.scan_clock(age, "repeat40", trace) == dict(
        decisions=6, startup=0, repeated_stamps=3, held_after_startup=3, age_us={"0": 3, "20000": 3})
    trace["scan"][17, -1] = .01
    with pytest.raises(ValueError, match="Held scan"):
        probe.scan_clock(age, "repeat40", trace)
    with pytest.raises(ValueError, match="age"):
        probe.scan_clock(age, "combined")


def test_delay_separates_masked_startup_from_the_first_real_stamp_zero():
    trace = trace_with_stamps(np.repeat([0, 0, 0, 20_000, 40_000, 60_000], 10))
    trace["scan"][20:, 0] = np.repeat([.1, .2, .3, .4], 10)
    age = np.r_[np.arange(20), np.tile(np.arange(20, 30), 4)] * 2000
    assert probe.scan_clock(age, "delay40", trace) == dict(
        decisions=6, startup=2, repeated_stamps=2, held_after_startup=0,
        age_us={"0": 1, "20000": 1, "40000": 4})
    trace["scan"][19, 1] = .1
    with pytest.raises(ValueError, match="startup"):
        probe.scan_clock(age, "delay40", trace)
    trace["scan_timestamp_us"][41] += 2000
    with pytest.raises(ValueError, match="clock"):
        probe.scan_clock(age, "delay40", trace)


def test_pairing_cannot_cancel_different_seeds_or_schedules():
    refs, cases = probe.matrix()
    rows = []
    for actor in probe.ACTORS:
        for c in refs + cases:
            name = c.get("schedule", "combined")
            positive = (actor, name) in (("step_s1", "combined"), ("fusion_s2", "combined"))
            clock = dict(decisions=5, startup=0, repeated_stamps=0, held_after_startup=0, age_us={"0": 5})
            rows.append(dict(actor=actor, course=c["course"], schedule=name, passed=positive, clock=clock,
                             clean_pass=False, fall=not positive, stop=False, wall=True, pit=False))
    summary = probe.totals(rows[::-1])
    pair = summary["combined"]["fusion_vs_step"]["passed"]
    assert pair["gained"] == ["s2/"+c["course"] for c in refs]
    assert pair["lost"] == ["s1/"+c["course"] for c in refs]
    assert summary["delay40"]["vs_combined"]["fusion"]["passed"]["lost"] == pair["gained"]
    assert summary["combined"]["clock"]["age_us"] == {"0": 100}
    with pytest.raises(ValueError, match="pairing"):
        probe.totals(rows[:-1] + [rows[0]])
