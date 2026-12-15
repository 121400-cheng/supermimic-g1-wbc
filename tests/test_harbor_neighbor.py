"""Offline regression of the preserved 262/267 mm pair and early termination."""

import pytest

from tools.harbor_fork import compare, neighbor
from tools.harbor_handoff.protocol import raw
from tools.harbor_timing.plan import csv_bytes

OUT = neighbor.OUT


def test_frozen_neighbor_pair():
    table, data = compare.compare()
    assert data == raw(OUT / "verification.json")
    assert csv_bytes(table) == (OUT / "comparison.csv").read_bytes()
    assert data["noop_ticks"] == 1430 and data["common_ticks"] == 854
    assert data["jump_ticks"] == [936, 949, 996, 998]
    assert len(data["solver_us"]) == 4 and data["over_budget"] == 0
    assert [
        data["first_change_ms"][k] for k in ("tx", "rx", "post", "support", "wall")
    ] == [4142, 4156, 4158, 4236, 4238]
    assert [r["linked_receipts"] for r in table] == [1450, 1450, 1425, 849]
    assert [r["first_wall_ms"] for r in table] == [4414, 4184, 5058, 4238]
    assert [r["common_wall_ticks"] for r in table] == [3, 15, 2, 124]
    assert [r["common_jumps"] for r in table] == [9, 8, 4, 4]
    assert [r["episode_ms"] for r in table] == [7000, 7000, 7000, 5848]
    assert [r["common_end_ms"] for r in table] == [7000, 7000, 5848, 5848]
    assert [r["fall"] for r in table] == [False, False, False, True]
    assert [r["route_complete"] for r in table] == [True, True, True, False]
    assert not any(r["clean"] for r in table)
    assert (
        sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
        < neighbor.protocol()["max_bytes"]
    )


def test_no_unobserved_or_duplicated_jumps():
    d = {"score": {"ticks": 10, "above950": 2}}
    with pytest.raises(ValueError, match="Missing jump times"):
        compare.count_jumps(d, 8)
    assert compare.count_jumps(dict(d, jump_ticks=[7, 8]), 8) == 1
    for bad in ([7, 7], [7, 10], [-1, 3], [7]):
        with pytest.raises(ValueError, match="Invalid jump times"):
            compare.count_jumps(dict(d, jump_ticks=bad), 8)


def test_check_packets_even_after_other_branch_ended():
    record = raw(OUT / "shadow.json")["normal"]
    rows = compare.trace(OUT, "shadow", "normal", record)
    with pytest.raises(ValueError, match="Unexpected end"):
        compare.packets(rows[:854], 2070, 3500)
    rows[-1]["rx"] = "0" * 64
    with pytest.raises(ValueError, match="Wrong payload"):
        compare.packets(rows, 2070, 3500)
    rows[-1]["scan"] = "7000000"
    with pytest.raises(ValueError, match="Bad packet time"):
        compare.packets(rows, 2070, 3500)


def test_parent_specialization_rejects_source_drift():
    with pytest.raises(ValueError, match="Parent changed"):
        neighbor.checked("abc abc", [("abc", "def", 1)])
