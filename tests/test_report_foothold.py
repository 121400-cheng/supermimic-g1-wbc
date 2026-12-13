import pytest

from tools.report_foothold import ARMS, SEEDS, summarize


def trials():
    for arm in ARMS:
        for seed in SEEDS:
            for course in ("a","b"):
                for profile in ("fixed","combined","clean"):
                    ok = ((seed == "s1" or course == "a") if arm == "contact" else course == "b")
                    yield dict(arm=arm, seed_id=seed, course=course, case=course+profile, scene="gap",
                               profile=profile, split="new", wall=not ok, clean_pass=ok, passed=ok,
                               pit=False, fall=not ok, drop=False, stop=False)


def test_route_sensitivity_and_matched_pairs():
    report = summarize(list(reversed(list(trials()))))
    assert report["main"]["n"] == 12
    assert report["gap"]["contact"]["clean_pass"] == 9
    paired = report["gap"]["comparisons"]["contact_vs_control"]["clean_pass"]
    assert paired == dict(delta=3,gained=6,lost=3,by_seed={"s1":3,"s2":0},
                          by_course={"a":6,"b":-3},omit_one_course_net=[-3,6])
    assert report["gap"]["comparisons"]["isolated_contact_vs_contact"]["wall"]["delta"] == 3
    assert report["gap"]["interaction"]["clean_pass"] == dict(
        delta=-3,by_seed={"s1":-3,"s2":0},by_course={"a":-6,"b":3},omit_one_course_net=[-6,3])


def test_refuse_missing_or_duplicate_pairs():
    rows = list(trials())
    for bad in (rows[1:],rows + rows[:1],[r for r in rows if r["seed_id"]=="s2"]):
        with pytest.raises(ValueError):
            summarize(bad)
