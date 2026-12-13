"""Selection is deterministic and uses complete three-arm held-out cases."""

import pytest

from tools.step_demo import ROLES, candidates, choose, title


def fixture(key, passed, clean=(False, False, False), scene="gap", split="holdout", seed="s1"):
    return [
        dict(
            actor=f"{role}_{seed}",
            case=key,
            course=key,
            scene=scene,
            split=split,
            passed=p,
            clean_pass=c,
            wall=not c,
            fall=not p,
            stop=False,
            end_x_m=5 if p else 1,
            profile="clean",
            speed_cm_s=80,
            seed=123,
        )
        for role, p, c in zip(ROLES, passed, clean, strict=True)
    ]


def test_two_directions_and_exact_seed_matching():
    up = fixture("up", (False, False, True))
    down = fixture("down", (True, True, False), seed="s2")
    neutral = fixture("same", (True, False, False))
    irrelevant = fixture("prior", (True, True, False), split="regression") + fixture(
        "flat", (False, False, True), scene="flat"
    )
    rows = neutral + down + up + irrelevant
    picked = choose(candidates(rows))
    assert [(r["case"], r["seed"]) for r in picked] == [("up", "s1"), ("down", "s2")]
    assert choose(candidates(list(reversed(rows)))) == picked
    assert "落点组通过" in title(picked[0]) and "落点组未通过" in title(picked[1])
    with pytest.raises(ValueError, match="Missing"):
        candidates(up[:2] + down[2:])
    with pytest.raises(ValueError, match="repeated"):
        candidates(2 * up)


def test_clean_pass_fallback_and_context_guards():
    a = fixture("a", (True, True, True), (False, False, True))
    b = fixture("b", (False, True, True), (False, True, False))
    pair = choose(candidates(b + a))
    assert [r["delta_clean"] for r in pair] == [1, -1]
    assert "无碰通过" in title(pair[0])
    a[2]["speed_cm_s"] = 90
    with pytest.raises(ValueError, match="Nonmatching"):
        candidates(a)
    with pytest.raises(ValueError, match="two"):
        choose(candidates(b))


def test_secondary_loss_preferred_to_showing_only_pass_gains():
    a = fixture("up", (False, False, True))
    b = fixture("again", (True, False, True))
    c = fixture("less_clean", (False, True, True), (False, True, False))
    pair = choose(candidates(a + b + c))
    assert pair[0]["delta_pass"] == 1
    assert pair[1]["delta_clean"] == -1
