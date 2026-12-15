"""Bundle invariants, native mailbox stress, obsolescence and matched outcomes."""

import json
import shutil
import subprocess
import pytest
from tools import pulse_review as study


def test_native_clock_and_guard(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++20 compiler required")
    exe = tmp_path / "dispatch"
    subprocess.run(
        [
            compiler,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c++20",
            "-pthread",
            "-O2",
            study.BASE / "tests/pulse_dispatch.cpp",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True, timeout=20)


def test_standalone_review_current():
    files = study.pack()
    assert len(files) == 11
    for k, payload in files.items():
        assert payload == (study.OUT / k).read_bytes(), k
    assert len(files["scores.csv"].splitlines()) == 1038
    report = json.loads(files["summary.json"])
    assert not report["promote"]
    assert not report["stats"]["routes"]["pairs"]["pulse/defer"]["clear"]
    assert not report["stats"]["prior"]["pairs"]["pulse/mirror"]["clear"]


def test_delays_and_noninterference():
    data = study.load("async")
    assert len(data["rows"]) == 560
    for r in data["rows"]:
        arm = r["actor"].split("_")[0]
        assert not r["unresolved"]
        if arm == "stall":
            assert not r["rx_ticks"] and not r["plans"]
            assert r["posted"] == r["drops"][1]
        for evt in r["events"]:
            assert not evt["solver_us"]
            if not evt["reason"]:
                assert evt["age"] == data["delays_ms"][arm]
        if r["group"] == "nongap":
            assert r["passed"] and not r["posted"]


def test_native_wall_ages_and_trajectory_guard():
    live = study.load("live")
    for x in live["rows"]:
        table = x["timing_us"]
        for metric in table.values():
            assert metric["n"] == x["ticks"]
            assert 0 <= metric["p50"] <= metric["p99"] <= metric["peak"]
        for e in x["events"]:
            if not x["actor"].startswith("mirror"):
                assert (
                    e["solver_us"] > 0 and e["wall_ms"] * 1000 + 0.1 >= e["solver_us"]
                )
                if not e["reason"]:
                    assert 0 < e["age"] <= 10 and e["wall_ms"] <= 10
    raw = {(r["case"], r["actor"]): r for r in study.load("async")["rows"]}
    for r in study.load("screen")["rows"]:
        old = raw[r["case"], r["actor"]]
        assert r["identical"] == all(r[h] == old[h] for h in study.HASHES)
        assert r["identical"] or any(e["mismatch"] for e in r["events"])


def test_fresh_trajectory_clocks_and_challenges():
    data = study.load("routes")
    old = {r["case"].split("_v")[0] for r in study.load("async")["rows"]}
    names = {r["course"] for r in data["protocol"]["cases"]}
    assert len(names) == 5 and not old.intersection(names)
    aims = {}
    for r in data["rows"]:
        t = r["trace"]
        assert (t is not None) == bool(r["posted"])
        k = study.key(r)
        if not t:
            continue
        assert aims.setdefault(k, t["start_ms"]) == t["start_ms"]
        for j, row in enumerate(t["data"]):
            adopt, drop, _, _, side, goal, state, ff = row
            assert (side in (0, 1)) == (None not in (goal, state, ff))
            if adopt:
                assert not drop and r["first_ms"] <= t["start_ms"] + j * 2
    s = study.summarize(data["rows"])
    v = s["pairs"]["pulse/defer"]
    assert (
        v["n"] == 45
        and v["better"] == 35
        and v["fall"] == [1, 1]
        and v["passed"] == [2, 1]
    )
    assert v["delta"] == pytest.approx(-4.0779454)


def test_reject_missing_or_stale_data():
    r = study.load("routes")["rows"]
    with pytest.raises(ValueError, match="Duplicate"):
        study.summarize([*r, r[0]])
    with pytest.raises(ValueError, match="Incomplete"):
        study.summarize(r[1:])
    x = next(x for x in r if x["plans"])
    next(e for e in x["events"] if not e["reason"])["age"] = 12
    with pytest.raises(ValueError, match="Late adoption"):
        study.summarize(r)


def test_adjacent_geometry_only():
    grid = study.load("local")
    c = grid["protocol"]["cases"]
    assert len(c) == 27 and len({r["course"] for r in c}) == 9
    assert len({i["seed"] for i in c}) == 1
    for group in ("primary", "jitter", "dynamic"):
        assert len({tuple(i["flags"]) for i in c if i["group"] == group}) == 1
    assert len(grid["rows"]) == 108
