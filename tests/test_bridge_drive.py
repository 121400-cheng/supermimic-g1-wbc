"""Bridge drive. Published evidence, native receiver and independent replay."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import bridge_drive as d
from tools import pulse_drive as p

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 fixture"
)


def document():
    return json.loads(d.REPORT.read_bytes())


def test_published_pairings_and_selection():
    doc = document()
    assert not doc["default_enabled"]
    for path, expected in doc["sources"].items():
        assert not Path(path).is_absolute() and d.digest(d.ROOT / path) == expected
    h = doc["training"]
    assert h["n"] == 100 and doc["gain"] == h["selected"] == d.frozen()
    assert h["selected"] == min(h["history"], key=lambda x: x["loss"])["q"]
    assert not set(p.POSTURES) & set(p.accord.POSTURES)
    assert not set(p.SHAPES.values()) & set(p.accord.SHAPES.values())
    assert 68 not in p.RISES and set(p.ROUTES).isdisjoint(p.accord.ROUTES)
    assert not {r["sha256"] for r in doc["history"]} & {
        r["sha256"] for r in json.loads(p.accord.REPORT.read_bytes())["history"]
    }
    for r in h["history"]:
        delta = np.array(r["variable"]) - h["variable"]
        weighted = (
            delta
            + 0.4 * (np.array(r["jitter"]) - h["jitter"])
            + 3.0 * np.maximum(delta, 0.0)
        )
        assert r["loss"] == pytest.approx(
            weighted @ np.array([6.0, 2.0, 1.5, 1.0, 0.7, 0.12]), abs=1e-10
        )
    cases = doc["rows"]
    prior = json.loads(p.REPORT.read_bytes())
    d.verify_reference(cases["reference"], prior["rows"])
    assert {k: len(rows) for k, rows in cases.items()} == dict(
        reference=420, new_links=120, lag_8ms=300, lag_16ms=300
    )

    def keys(rows):
        return {tuple(r[k] for k in d.TAGS) for r in rows}

    paired = keys(
        [r for r in cases["reference"] if r["profile"] in d.GROUPS] + cases["new_links"]
    )
    assert keys(cases["lag_8ms"]) == keys(cases["lag_16ms"]) == paired
    assert len(paired) == 300
    for name, rows in cases.items():
        assert len(rows) == len(keys(rows))
        s = d.summarize(rows)
        assert s == doc["summary"][name]
        for r in rows:
            if r["profile"] not in d.GROUPS:
                assert r["bridge"] == r["pulse"]
            assert 0 <= r["bridge"]["delivered_max_step_nm"] <= 4.00001
        variable = s["variable"]
        assert (
            variable["paired"]["servo_rmse_mrad"]["lower"]
            + variable["paired"]["servo_rmse_mrad"]["higher"]
            <= variable["n"]
        )
    # Detect any inadvertent drift of the paired archive.
    cases["reference"][0]["pulse"]["servo_rmse_mrad"] += 1
    with pytest.raises(ValueError):
        d.verify_reference(cases["reference"], prior["rows"])


@NATIVE
def test_receiver_boundary_conditions(tmp_path):
    exe = tmp_path / "bridge-probe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-O2",
            d.HEADER.with_name("probe.cpp"),
            "-o",
            exe,
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([exe], check=True, timeout=10)


@NATIVE
def test_future_packet_changes_and_standalone_replay():
    doc = document()
    # Exercise a public subset without importing any private run inputs.
    geom = json.loads(p.REPORT.read_bytes())["geometry"]
    profiles = [np.full(500, 4), np.full(500, 4)]
    jobs = [
        r
        for r in p.heldout(geom, profiles)
        if r[0]["background"] == "stationary" and r[0]["profile"] == "mixed"
    ]
    jobs += list(d.new_links(jobs))
    traces = {(i, "stationary"): np.zeros((500, 4)) for i in range(2)}

    def pack(rows):
        return p.old.pack(p.tide.previous()["geometry"], rows, p.SHAPES, traces)

    original = jobs[0]
    tag, cfg, g, ref, delay = original
    # Change the future transport but keep the past exactly the same.
    k = tag["preload"] + 36
    changed = delay.copy()
    changed[k:] = 4
    paired = pack([original, (tag, cfg, g, ref, changed)])
    reports = doc["rows"]
    with d.engine() as lib:
        za, zb = np.split(p.run(lib, "pulse", paired), 2)
        assert np.array_equal(za[:k], zb[:k])
        assert not np.array_equal(za[k:, 11], zb[k:, 11])
        payload = pack(jobs)
        base = p.run(lib, "background", payload)
        for lag in (0, 8, 16):
            lib.latency(lag // 2)
            data = p.run(lib, "pulse", payload)
            selection = (
                reports[f"lag_{lag}ms"]
                if lag
                else reports["reference"] + reports["new_links"]
            )
            offset = 0
            for tag, _, _, ref, delay in jobs:
                sl = slice(offset, offset + len(ref))
                offset += len(ref)
                row = next(r for r in selection if d.tag_of(r) == d.tag_of(tag))
                values = d.compare_case(data[sl], base[sl], tag, ref, delay)
                for name in d.KEYS:
                    assert values[name] == pytest.approx(
                        row["bridge"][name], rel=0, abs=1e-8
                    )
                # Rebuild newest-arrived packet IDs without the reference helper.
                sent = np.arange(len(delay))
                installed = np.zeros(len(delay), dtype=int)
                arrivals = sent + delay
                eligible = arrivals < len(delay)
                np.maximum.at(installed, arrivals[eligible], sent[eligible])
                rx = np.maximum.accumulate(installed)
                assert np.array_equal(rx, data[sl, 11])
                steps = np.abs(np.diff(data[sl, 12:15], axis=0))
                assert steps.max() == pytest.approx(values["delivered_max_step_nm"])
                active = (rx >= tag["preload"]) & (rx < len(ref) - 101)
                # For a stationary background, the actual next angle is the
                # next row's input state. Verify the post-step error directly.
                measured = data[sl, 0:9:3][1:]
                observed = measured - ref[rx[:-1], :, 0]
                assert 1000 * np.sqrt(
                    np.mean(observed[active[:-1]] ** 2)
                ) == pytest.approx(values["servo_rmse_mrad"], rel=0, abs=1e-5)
            assert offset == len(data)


def test_authorisation_projection_and_event_pairs():
    from tools import bridge_drive_events as ev

    # A packet crosses zero, revokes, or shrinks a signed interval.
    rx = np.array([0, 1, 1, 3])
    torque = np.array(
        [[0.8, -0.8, 0.8], [1.6, -1.6, 1.6], [1.6, -1.6, 1.6], [0.0, 0.0, 0.5]]
    )
    permit = torque.copy()
    permit[3, 0] = -0.2
    table = ev.classify(rx, permit, torque)
    assert [table[3, j][:2] for j in range(3)] == [
        ("skip", s) for s in ("reverse", "zero", "shrink")
    ]
    assert table[3, 2][3] == pytest.approx(1.1)
    with pytest.raises(ValueError):
        ev.classify(np.array([0, 1, 0, 3]), permit, torque)
    with pytest.raises(ValueError):
        ev.classify(rx, permit, -torque)
    doc = document()["rows"]
    events = json.loads(ev.REPORT.read_bytes())
    for filename, h in events["sources"].items():
        assert d.digest(d.ROOT / filename) == h
    for name, s in events["series"].items():
        jobs = (
            doc[name]
            if name != "lag_0ms"
            else [r for r in doc["reference"] if r["profile"] in d.GROUPS]
            + doc["new_links"]
        )
        assert s["summary"] == ev.summarize(s["rows"])
        for t, r in zip(s["rows"], jobs, strict=True):
            assert d.tag_of(t) == d.tag_of(r)
            pairs = t["events"]
            assert len({(tick, axis) for tick, axis, *_ in pairs}) == len(pairs)
            for idx, arm in ((5, "pulse"), (6, "bridge")):
                assert (
                    sum(event[idx] is not None for event in pairs)
                    == r[arm]["above_950_joint_ticks"]
                )
            for tick, axis, seq, advance, kind, old, new in pairs:
                assert 0 <= seq <= tick and 0 <= axis <= 2
                assert kind == (
                    "hold" if advance == 0 else "single" if advance == 1 else "skip"
                )
                for values in (old, new):
                    if values is not None:
                        assert ev.LIMIT < values[1] <= 4.00001
                        assert values[2] <= values[1] + 1e-6
