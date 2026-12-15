"""Independent bounds for asynchronous cutoffs, clock corruption and post-trip motion."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from tools import foresight_watch as w

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)
MS = w.MS


def report():
    return json.loads(w.OUT.read_bytes())


def test_historical_exposure_and_uncertainty():
    data = report()
    for k, h in {**data["source_sha256"], **data["inputs"]}.items():
        assert w.sha(Path(k)) == h
    runs = w.capture()
    clock = data["clock"]
    assert len(runs) == clock["shared_clock_matches"] == 12
    expected = w.old.total(
        [w.old.exposure(r, range(len(r.events)), r.end) for r in runs]
    )
    assert expected == clock["baseline_total"] and expected["over_age_ns"] == 40_054_249
    assert w.BOUND == 1_050_000 and w.VALID == 8_000 * MS
    assert len(clock["corners"]) == 8
    for x in clock["corners"]:
        assert x["over_age_ns"] == x["added_stops"] == 0
        assert x["stop_episodes"] == [9]
        assert w.old.total(x["episodes"])["peak_hold_ns"] == x["peak_hold_ns"] < 60 * MS
        for t in (0, 1, MS - 1, 1001 * MS, w.VALID - 1):
            error = x["sync_residual_ns"] + t * x["drift_ppm"] // 1_000_000
            assert abs(error) <= w.BOUND


def test_phase_sweep_from_preceding_stamp():
    run = w.capture()[9]
    phases = report()["clock"]["phase_sweep"]
    assert len(phases["stops_ns"]) == 100 and phases["over_age_runs"] == 0
    for k, stop in enumerate(phases["stops_ns"]):
        origin = max(e[4] for e in run.events if e[0] < stop)
        remote = w.Scenario(run).remote(origin)
        deadline = remote - w.EPOCH - 8 * MS - w.BOUND + 58 * MS
        tick = deadline + (k * phases["step_ns"] - deadline) % phases["period_ns"]
        arrival = min((e[0] for e in run.events if e[0] >= deadline), default=run.end)
        assert stop == min(tick, arrival)
        assert stop - origin <= 60 * MS


def test_receiver_and_clock_falsification():
    result = report()["faults"]
    stall = result["cases"]["receiver_stall_54ms"]
    assert stall["shared_poll"]["over_age_ns"] == 30 * MS
    assert stall["independent"]["over_age_ns"] == 0
    assert result["drive_also_stalled"] == stall["shared_poll"]
    assert result["offset_residual_plus_5ms"]["over_age_ns"] > 0
    assert result["expired_anchor"]["reason"] == "sync_expired"
    assert result["expired_anchor"]["stop_ns"] == w.VALID
    assert result["excessive_uncertainty_30ms"]["reason"] == "expired_hold"
    for k, (_, reason, bad) in w.old.injection().items():
        r = result["cases"][k]["independent"]
        assert r["reason"] == ("none" if k == "receiver_clock_jump_back" else reason)
        assert r["rejected"] == bad


def test_thread_reports_measured_timing_even_when_late():
    rows = report()["threaded"]
    assert len(rows) == 8
    for r in rows:
        stamps = r["poll_ns"]
        assert stamps == sorted(stamps)
        assert all(x < 41_200_000 for x in stamps[:-1])
        assert stamps[-1] >= 41_200_000
        assert r["age_ns"] == stamps[-1] + 16 * MS
        assert r["exposure_ns"] == (
            max(0, r["age_ns"] - 60 * MS) if len(stamps) > 1 else 0
        )
        assert r["before_wake"] == (stamps[-1] < r["receiver_wake_ns"])


def test_motion_rows_summarized_without_censoring():
    physical = report()["physical"]
    assert physical["summary_sha256"] == w.SUMMARY
    assert physical["matrix_sha256"] == w.MATRIX
    rows = physical["episodes"]
    assert len(rows) == len({(r["actor"], r["case"]) for r in rows}) == 24
    assert all(
        r["drive"]["shared_prefix_sha256"] == r["receiver"]["shared_prefix_sha256"]
        for r in rows
    )
    for name, expected in (("drive", 1630), ("receiver", 1654)):
        runs = [r[name] for r in rows]
        s = w.summary(runs)
        assert s == physical["modes"][name]
        assert s["failed_within_ms"]["400"] == 0
        assert s["failed_within_ms"]["800"] == {"receiver": 22, "drive": 21}[name]
        for r in runs:
            assert r["trip_ms"] == expected
            assert r["last_source_ms"] == 1572
            assert r["peak_hold_ms"] == expected - 1572
            assert r["over_age_ms"] == max(0, expected - 1632)
            assert set(r["trajectory"]) == {"0", "100", "200", "400", "800"}
            assert (
                r["first_failed_survival_ms"] is None
                or 0 < r["first_failed_survival_ms"] <= 800
            )


@NATIVE
def test_drive_replay_and_latch(tmp_path):
    exe = w.compile_probe(tmp_path)
    assert w.faults(exe) == report()["faults"]
    assert w.sweep(exe, w.capture()) == report()["clock"]
    source = tmp_path / "test.cpp"
    source.write_text("""
#include "drive.hpp"
#include <cassert>
using namespace foresight::watch;
int main(){
    Drive drive(0,0);
    Stamp valid{1,1,epoch,epoch};
    Stamp newer{2,2,epoch+50*ms,epoch+57*ms};
    assert(drive.poll(epoch,&valid)==Verdict::accept);
    assert(drive.poll(epoch+58*ms-1)==Verdict::hold);
    assert(drive.poll(epoch+58*ms,&newer)==Verdict::damp);
    assert(drive.poll(epoch+59*ms,&newer)==Verdict::damp);
    Drive rewind(0);
    assert(rewind.poll(epoch+1)==Verdict::idle);
    assert(rewind.poll(epoch,&valid)==Verdict::damp);
    assert(rewind.poll(epoch+2,&valid)==Verdict::damp);
    Drive stamps(0);
    Stamp bad{1,1,0,epoch};
    assert(stamps.poll(epoch,&bad)==Verdict::damp);
    assert(stamps.poll(epoch,&valid)==Verdict::damp);
    Drive renewal(0);
    assert(renewal.poll(epoch+validity-1)==Verdict::idle);
    assert(renewal.poll(epoch+validity)==Verdict::damp);
    try { Drive invalid(0,58*ms); return 2; }
    catch(const std::invalid_argument&) {}
}
""")
    subprocess.run(
        [
            "g++",
            "-Wall",
            "-Werror",
            "-std=c++20",
            "-I",
            w.HERE,
            source,
            "-o",
            tmp_path / "test",
        ],
        check=True,
    )
    subprocess.run([tmp_path / "test"], check=True)


@NATIVE
@pytest.mark.skipif(
    os.getenv("FORESIGHT_MOTION_REPLAY") != "1",
    reason="Requires historical Cadence logs, models and MJB",
)
def test_full_motion_reproduction(tmp_path):
    assert w.rollout(tmp_path) == report()["physical"]
