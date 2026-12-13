"""Regressions for the STEP paired controls, target geometry and physical response."""
from copy import deepcopy

import numpy as np
import pytest

from tools.calibrate_step import cases, rank, totals
from tools.eval_step import ACTORS
from tools.report_step import decide, paired
from tools.step_response import aggregate, differences
from tools.step_targets import edge_metrics, filter_edges, summarize
from tools.step_view import track


def test_calibration_never_uses_test_routes_or_training_profiles():
    assert len(cases())==8 and all(c["profile"]=="fixed" and c["split"]=="regression" for c in cases())
    with pytest.raises(ValueError):
        totals([])
    t = dict(passed=6,clean_pass=1,fall=9,wall_ms_on_pass=100)
    assert rank(dict(totals=t,gain=.045))>rank(dict(totals=t,gain=.125))
    assert rank(dict(totals=t,gain=.125))>rank(dict(totals=dict(t,clean_pass=0,passed=8),gain=.045))


def test_bank_is_signed_and_filter_only_uses_past():
    gaps = np.array([[1.,1.25],[2.65,2.94]])
    # An estimated target 60 mm past the inferred far lip can lie inside the real opening.
    far = edge_metrics(.9,.27,.35,.33,True,gaps)
    near = edge_metrics(2.4,.33,.25,.26,False,gaps)
    assert far["opening"]==1 and near["opening"]==2
    assert far["target_margin_mm"]==pytest.approx(-20)
    assert near["target_margin_mm"]==pytest.approx(-10)
    result = summarize([dict(r,actor="step_s1",case="test",valid=True,loaded=False,xf_error_mm=4)
                        for r in (far,near)])
    assert result["target"]["outside_bank"]==2 and result["filtered"]["under_30mm"]==0
    with pytest.raises(ValueError):
        edge_metrics(.9,.27,.35,.31,True,gaps)
    a = np.array([.5,.5,.5,.325,.325,1.])
    visible = np.array([True,False,True,True,True,True])
    smooth = filter_edges(a,visible,np.ones(6))
    assert smooth[2]==.5 and smooth[3]==pytest.approx((.325+.48)/2) and smooth[5]==1.
    np.testing.assert_array_equal(smooth[:4],filter_edges(a[:4],visible[:4],np.ones(4)))


def test_paired_requires_every_actor_and_keeps_seed_and_course_sign():
    rows = [dict(actor=a,case=c,course=c,profile="clean",scene="gap",split="holdout",
                 passed=(a=="step_s1" and c=="A") or (a=="lift_s2" and c=="B"),
                 clean_pass=False,fall=False,stop=False,drop=False,wall=False,pit=False,
                 csv_sha256=a,servo_sha256=a,wall_ms=20) for a in ACTORS for c in "AB"]
    group = paired(rows)
    match = group["paired"]["step_vs_lift"]["passed"]
    assert match["net"]==0 and match["gained"]==match["lost"]==1
    assert match["by_seed"]=={"s1":1,"s2":-1} and match["omit_one_course_net"]==[-1,1]
    for incomplete in (rows[:-1],rows+[rows[0]],[dict(rows[0],course="other"),*rows[1:]]):
        with pytest.raises(ValueError):
            paired(incomplete)


def test_gate_keeps_nongap_and_clean_pass_separate():
    stats = {}
    for split in ("holdout","regression"):
        for scene in ("gap","nongap"):
            metrics = dict(passed=dict(net=3),clean_pass=dict(net=1),fall=dict(net=0),identical=6)
            stats[scene+"_"+split] = dict(n=6,paired={k:deepcopy(metrics) for k in
                                                ("step_vs_lift","step_vs_base","lift_vs_base")})
    traces = dict(overall=dict(max_actor_error=0,max_target_error_rad=0,max_onnx_error=0,max_base_error=0,
                               nongap_active_frames=0,max_delta_rad=.12))
    stress = dict(stats={a:dict(nongap_same_csv_as_base=3,nongap_actions=dict(frames=300,active_frames=0))
                         for a in ACTORS})
    good = decide(stats,traces,stress)
    assert good["arms"]["step"]["improved"] and not good["promote"]
    stats["gap_holdout"]["paired"]["step_vs_base"]["clean_pass"]["net"] = 0
    stress["stats"]["lift_s2"]["nongap_actions"]["active_frames"] = 1
    bad = decide(stats,traces,stress)
    assert bad["arms"]["step"]["retained"] and not bad["arms"]["lift"]["retained"]
    assert bad["recommendation"]=="retain_reference"


def test_response_requires_identical_prefix_and_respects_terminal_ticks():
    ref = np.zeros(100,dtype=[(k,"f8") for k in ("left_ankle_x","left_sole_z","left_wall","right_wall")])
    trial = ref[:79].copy()
    trial["left_ankle_x"][29:] = -.01
    trial["left_sole_z"][29:] = .002
    corr = np.zeros((8,2))
    corr[2,0] = -.04
    row = differences(ref,trial,corr)
    assert row["first_ms"]==40 and row["directed_x_20"]==10 and row["z_20"]==2
    stats = aggregate([row],"directed_x")
    assert stats["delays"]["100"]["n"]==1 and stats["delays"]["160"]["n"]==0
    trial["left_wall"][19] = 1
    with pytest.raises(ValueError,match="pre-intervention"):
        differences(ref,trial,corr)


def test_inspector_keeps_partial_blocks_and_exact_contact_side():
    d = np.zeros(13,dtype=[(k,"f8") for k in ("t","left_wall","right_wall","left_ankle_x",
                                              "right_ankle_x","left_sole_z","right_sole_z")])
    d["t"] = np.arange(1,14)/500
    d["right_wall"][6:12] = 1
    d["left_wall"][8] = 1
    d["right_ankle_x"][6] = .931
    d["left_sole_z"][-1] = -.022
    result = track(d)
    assert result["first"]==14 and result["impact"]==[931]
    assert result["wall"]==[8,12] and result["mm"][-1][1]==-22
    with pytest.raises(ValueError,match="clock"):
        track(d[1:])
