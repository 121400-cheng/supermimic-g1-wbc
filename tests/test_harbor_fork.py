"""Check the archived same-state experiment without starting MuJoCo."""

import pytest
from tools.harbor_fork import alignment, review
from tools.harbor_handoff.protocol import raw


def test_sequential_parent_and_single_bypass():
    data = alignment.report()
    assert data == raw(review.OUT / "alignment.json")
    assert data["frames"] == 1456
    assert data["linked_receipts"] == [1450, 1450]
    assert data["first_change_ms"]["tx"] == 4090
    assert data["first_change_ms"]["rx"] == 4100
    assert data["first_change_ms"]["post"] == 4102
    assert len(data["solver_us"]) == 8
    assert not raw(review.OUT / "attempt-01.json")["split"]
    normal = raw(review.OUT / "noop-review.json")
    assert normal["normal"] == normal["child"]
    assert not any(normal["first_change_tick"].values())
    paired = raw(review.OUT / "shadow-review.json")
    assert paired["normal"]["wall_first_ms"] == 4414
    assert paired["child"]["wall_first_ms"] == 4184
    assert paired["normal"]["admits"] == [2044]
    assert paired["child"]["admits"] == [2166]
    assert paired["normal"]["wall_ticks"] == 3 and paired["child"]["wall_ticks"] == 15


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("split_tasks", "2", "Fork clock"),
        ("skip", "1", "Fork clock"),
        ("prefix_replies", "0", "Fork clock"),
        ("pre", "0" * 64, "Broken integration"),
        ("sensor", "99999999", "Future packet"),
        ("drop", "5", "Unexpected suppression"),
        ("input", "", "Missing SHA256"),
    ],
)
def test_reject_missing_or_different_state(field, value, message):
    z = alignment.table("noop-child")
    z[1][field] = value
    with pytest.raises(ValueError, match=message):
        review.check_trace(z, {"ticks": 3500}, False)


def test_reject_unpaired_clock_or_payload():
    z = alignment.table("shadow-child")
    with pytest.raises(ValueError, match="Truncated"):
        alignment.link(z[:-1])
    z[200]["rx"] = "0" * 64
    with pytest.raises(ValueError, match="Wrong packet"):
        alignment.link(z)
    z[0]["source"] = str(int(z[0]["now"]) + 1)
    with pytest.raises(ValueError, match="Invalid timestamp"):
        alignment.link(z)


def test_frozen_scenario_and_storage():
    protocol = review.protocol()
    assert protocol["actor"] == "hexpire_s2"
    assert protocol["split_tick"] == review.K
    assert (
        sum(f.stat().st_size for f in review.OUT.rglob("*") if f.is_file())
        <= 50 * 1024**2
    )
