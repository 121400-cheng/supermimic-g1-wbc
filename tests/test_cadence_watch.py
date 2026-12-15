"""Clock reconstruction, deadline boundaries, release sequence and receiver fault coverage."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import cadence_watch as w

MS = w.MS
NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def report():
    return json.loads(w.OUT.read_bytes())


def test_original_receiver_exposure_and_provenance():
    data = report()
    for k, h in data["source_sha256"].items():
        assert w.live.sha(Path(k)) == h
    for k, h in data["inputs"].items():
        assert w.live.sha(w.ROOT / k) == h
    observed = data["observed"]
    assert observed["over_age_ns"] == 40_054_249
    assert observed["over_age_writes"] == 23
    groups = w.live.decode((w.ROOT / "live.csv.gz").read_bytes())
    captures = [w.capture(rows) for rows in groups]
    assert len(captures) == 12
    for r, b in zip(captures, observed["episodes"], strict=True):
        raw = w.exposure(r, range(len(r.events)), r.end)
        assert all(b[k] == v for k, v in raw.items())
    assert sum(len(r.events) for r in captures) == 35119


def test_analytic_stall_and_phase_sweep():
    data = report()
    rows = w.live.decode((w.ROOT / "live.csv.gz").read_bytes())[9]
    expiry = rows[1482 - rows[1482]["applied_age_us"] // 2000]["begin"] + w.LIMIT
    assert rows[1482]["write"] < expiry < rows[1483]["write"]
    profiles = data["profiles"]
    for mode in ("arrival", "poll", "reserved"):
        p = profiles[mode]
        assert p["stop_episodes"] == [9] and p["added_stops"] == 0
        assert p["over_age_writes"] == 0
        assert p["censored_ns"] == rows[-1]["write"] - p["episodes"][9]["stop_ns"]
    assert profiles["arrival"]["over_age_ns"] == rows[1483]["write"] - expiry
    assert profiles["poll"]["over_age_ns"] == (-expiry) % MS
    assert profiles["reserved"]["over_age_ns"] == 0
    assert profiles["tight"]["no_prior_exposure_stops"] == 11
    for name, detail in data["phase_sweep"].items():
        threshold = expiry - profiles[name]["reserve_ns"]
        exposure = [
            max(0, threshold + (phase - threshold) % MS - expiry)
            for phase in range(0, MS, detail["step_ns"])
        ]
        assert detail["phases"] == len(exposure) == 100
        assert detail["worst_over_ns"] == max(exposure)
        assert detail["over_age_count"] == sum(v > 0 for v in exposure)


def test_no_fabricated_thread_deadline():
    records = report()["threaded"]
    assert len(records) == 5
    for rec in records:
        samples = rec["receiver_ns"]
        assert samples == sorted(samples)
        assert samples[-1] == rec["trip_after_ns"] >= 42 * MS
        assert all(t < 42 * MS for t in samples[:-1])
        assert rec["age_at_trip_ns"] == 16 * MS + samples[-1]
        assert rec["before_producer_wake"] == (samples[-1] < rec["producer_pause_ns"])
        assert rec["held_over_ns"] == (
            max(0, samples[-1] - 44 * MS) if len(samples) > 1 else 0
        )


def test_fault_controls():
    cases = report()["faults"]
    assert set(cases) == set(w.injection())
    for key, (_, reason, rejections) in w.injection().items():
        assert cases[key]["reserved"]["reason"] == reason
        assert cases[key]["reserved"]["rejected"] == rejections
    assert cases["producer_stall_54ms"]["reserved"]["over_age_ns"] == 0
    assert cases["producer_stall_54ms"]["arrival"]["over_age_ns"] == 30 * MS
    assert cases["receiver_stall_54ms"]["reserved"]["over_age_ns"] == 30 * MS
    assert cases["drop_50ms"]["arrival"]["over_age_ns"] == 26 * MS
    assert cases["drop_8ms"]["reserved"]["stop_ns"] is None


@NATIVE
def test_native_all_cases_and_write_boundaries(tmp_path):
    exe = w.compile_probe(tmp_path)
    saved = report()
    for k, v in w.study(exe).items():
        assert v == saved[k]

    def one(t):
        return w.Run([(t, t, 1, 1, 0, 5 * MS)], t)

    early, edge = w.probe(
        exe, [(one(t), (2 * MS, 0), 0) for t in (58 * MS - 1, 58 * MS)]
    )
    assert early["reason"] == "none" and early["accepted"] == 1
    assert edge["reason"] == "stale_packet" and edge["accepted"] == 0
    tie = w.Run(
        [
            (20 * MS, 20 * MS, 1, 1, 0, 16 * MS),
            (58 * MS, 58 * MS, 2, 2, 40 * MS, 56 * MS),
        ],
        59 * MS,
    )
    (result,) = w.probe(exe, [(tie, w.PROFILES["reserved"], 0)])
    assert result["reason"] == "expired_hold" and result["accepted"] == 1
    assert result["stop_ns"] == 58 * MS


@NATIVE
def test_watch_latches_until_explicit_reconstruction(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text("""
    #include "watch.hpp"
    #include <cassert>
    using namespace cadence;
    int main() {
        Watch w;
        assert(w.update(80*ms)==Verdict::idle);
        Stamp a{1,1,70*ms,75*ms};
        Stamp b{2,1,70*ms,90*ms};
        Stamp c{3,2,129*ms,130*ms};
        assert(w.update(81*ms,&a)==Verdict::accept);
        assert(w.update(93*ms,&b)==Verdict::accept);
        assert(w.update(127*ms,&a)==Verdict::reject);
        assert(w.update(128*ms)==Verdict::damp);
        assert(w.update(131*ms,&c)==Verdict::damp);
        Watch restart;
        assert(restart.update(131*ms,&c)==Verdict::accept);
    }
    """)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-I",
            w.HERE,
            src,
            "-o",
            tmp_path / "unit",
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([tmp_path / "unit"], check=True, timeout=10)
