import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")
from tools.check_stride import branch_metrics, summarize  # noqa: E402
from tools.report_stride import ACTORS, summarize as paired  # noqa: E402
from tools.stride_review import decide  # noqa: E402


def test_branch_counterfactual_is_not_observed_step():
    scan = np.zeros((4,7,9),dtype=np.float32)
    scan[1:3,1:4,2] = -.6
    base = np.zeros((4,29))
    base[1:] += .5
    expert = base+1.
    actual = base.copy()
    actual[1:3] = expert[1:3]
    args = (scan.reshape(4,-1),base,expert,actual)
    row = branch_metrics(*args,actual,np.full(29,.2))
    assert row["active"] == 2 and row["switches"] == 2
    assert row["transitions"][0]["branch_delta_rad"] == pytest.approx(.2)
    assert row["transitions"][0]["step_rad"] == pytest.approx(.3)
    assert summarize([dict(row,scene="gap")])["nongap_active"] == 0
    with pytest.raises(ValueError,match="mismatch"):
        branch_metrics(*args,base,np.ones(29))


def test_strict_pairing_and_per_route_sensitivity():
    rows = []
    for name in ACTORS:
        for case in ("a","b","c"):
            result = (case!="b" if name.startswith("plan_") else case=="b")
            rows.append(dict(split="holdout",actor=name,scene="gap",case=case,course=case,passed=result,
                             fall=not result,drop=False,stop=False,wall=False,pit=False,clean_pass=result,
                             wall_ms=0,csv_sha256=str(result),servo_sha256="same"))
    data = paired(rows)["gap_holdout"]
    assert data["n"] == 6
    effect = data["paired"]["plan_vs_route"]
    assert effect["identical"] == 0
    assert effect["passed"]["by_seed"] == {"s1":1,"s2":1}
    assert effect["passed"]["omit_one_course_net"] == [0,4]
    for invalid in (rows[:-1],rows+rows[:1]):
        with pytest.raises(ValueError):
            paired(invalid)


def test_no_gain_claim_after_regression_or_trajectory_drift():
    noise = dict(stats={a:dict(non_gap_csv=dict(degraded_vs_default=3),non_gap=dict(count=3),
                              route=dict(non_gap_frames=40,non_gap_triggers=0)) for a in ACTORS})
    traces = dict(overall=dict(max_actor_error=1.e-6,max_selected_error=0,nongap_active=0))
    stats = {}
    for split in ("regression","holdout"):
        stats["nongap_"+split] = dict(n=4,paired={a+"_vs_default":dict(identical=4) for a in ("route","plan")})
        stats["gap_"+split] = dict(paired={"plan_vs_"+a:dict(passed=dict(net=1),fall=dict(net=0),
                                             clean_pass=dict(net=1)) for a in ("default","monitor")})
    assert decide(stats,traces,noise)["improved"]
    stats["gap_regression"]["paired"]["plan_vs_monitor"]["clean_pass"]["net"]=-1
    assert not decide(stats,traces,noise)["improved"]
    assert decide(stats,traces,noise)["retained"]
    noise["stats"]["route_s1"]["route"]["non_gap_triggers"]=3
    assert not decide(stats,traces,noise)["retained"]
