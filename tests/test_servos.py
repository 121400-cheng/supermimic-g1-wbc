"""Causal, leakage and reproducibility checks, independent of the downloaded trials."""
import json

import numpy as np
import pytest

from tools import servo_network as net, servo_rich as rich, servo_transfer, servo_holdout
from tools.assess_servos import metrics, predict
from tools.assess_transfer import aggregate, hold
from tools.identify_servos import raw_physics, single_paths
from tools.servo_shadow import outside
from tools.predict_servo import read_csv

PHYSICS = dict(natural_hz=4.,damping_ratio=.7,gain=.88,delay_ms=8.,play_rad=.001,friction_rad=.004)


def trial():
    t = np.arange(1200,dtype=np.int64)*2_000_000
    t[300:] += 150000
    u = .07*np.sin(t*1e-8)
    return t,u,.8*u[t<net.SECOND]


def test_splits_are_distinct(tmp_path):
    first = single_paths(tmp_path)
    extra = servo_holdout.records()
    transfer = servo_transfer.records()
    assert len({m["sha256"] for _,m in first.values()}|{r[-1]["sha256"] for r in extra+transfer})==84
    assert len([r for r in transfer if r[2]=="c"])==12
    assert all(w in ("chirp","sine-sweep") for _,w,p,_,_ in transfer if p=="c")


def test_feedback_after_calibration_cannot_leak_into_input(tmp_path):
    path = tmp_path/"input.csv"
    head = "time_ns,command_q,actual_q\n"
    offset = 10**18
    prefix = "".join(f"{offset+i*2000000},0.01,0.2\n" for i in range(500))
    path.write_text(head+prefix+f"{offset+10**9},0.4,not-a-measurement\n")
    t,u,q = read_csv(path)
    assert t[-1]==10**9 and u[-1]==.4 and len(q)==500
    path.write_text(head+prefix+f"{offset+2000000},0.01,0.2\n")
    with pytest.raises(ValueError):
        read_csv(path)


def test_cannot_compose_independent_training_boxes():
    boxes = np.array([[[0,1],[2,3]],[[3,3],[4,4]]])
    x = np.array([[1.,1.],[1.,4.],[3.,3.],[2.5,2.5]])
    assert outside(x,boxes).tolist()==[False,True,False,True]


def test_no_lookahead_or_prefix_mismatch():
    t,u,prefix = trial()
    mask = t>=net.SECOND
    altered = u.copy()
    altered[760:] *= -5
    for arm in rich.ARMS:
        x,y = rich.inputs(t,u,PHYSICS,arm)
        xx,yy = rich.inputs(t,altered,PHYSICS,arm)
        np.testing.assert_array_equal(xx[:760],x[:760])
        np.testing.assert_array_equal(yy[:760],y[:760])
        assert x[0].max()==x[0].min()==0.
    np.testing.assert_array_equal(net.features(t,u)[:760],net.features(t,altered)[:760])
    np.testing.assert_allclose(net.features(t,u+2.),net.features(t,u),atol=1e-12)
    with pytest.raises(ValueError):
        net.calibrate(t,u,np.r_[prefix,0])
    with pytest.raises(ValueError):
        net.features(t[::-1],u)
    calibrated = net.calibrate(t,u,prefix)
    np.testing.assert_allclose(calibrated[mask]-u[mask], (prefix-u[:len(prefix)])[100:].mean())


def test_irregular_zoh_and_gain():
    t,u,_ = trial()
    h = hold(t,u)
    np.testing.assert_allclose(h[:10],u[0])
    # The sample at 600.15 ms is unavailable at the 600 ms grid event.
    assert h[300]==u[299]
    out = net.features(t,u)
    assert out[305,0]==u[300]-u[305]
    assert out[304,0]==u[299]-u[304]
    assert out[99,0]==0.


def test_zero_residual_reduces_to_same_physics():
    t,u,prefix = trial()
    n = len(net.LAGS_MS)-1
    w = {"skip.weight":np.zeros((1,n)), "net.0.weight":np.zeros((2,n)), "net.0.bias":np.zeros(2),
         "net.2.weight":np.zeros((2,2)), "net.2.bias":np.zeros(2), "net.4.weight":np.zeros((1,2))}
    cfg = dict(members=[dict(weights=w)],x_scale=np.ones(n),y_scale=1.,lags_ms=net.LAGS_MS[1:].tolist())
    params = dict(physics=dict(selected="linear",linear=PHYSICS),fir=dict(taps=[1]+[0]*n),actuator=cfg,residual=cfg)
    pred = predict(t,u,prefix,params)
    np.testing.assert_array_equal(pred["residual"],pred["physics"])
    np.testing.assert_array_equal(pred["actuator"],pred["command"])
    np.testing.assert_allclose(pred["residual"][:,0],net.calibrate(t,raw_physics(t,u,PHYSICS),prefix))


def test_exported_predictor_and_fit_ignore_post_fit_labels():
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        t = np.arange(6400,dtype=np.int64)*10_000_000
        u = np.sin(t*1e-8)*.1
        q = np.roll(u,3)
        a = (t,u,q,u)
        changed = q.copy()
        changed[t>=62e9] = np.nan
        b = (t,u,changed,u)
        fit = net.fit(a,a,seeds=(11,),epochs=2)
        assert fit == net.fit(b,b,seeds=(11,),epochs=2)
        y = net.predict_members(t,u,q[t<1e9],json.loads(json.dumps(fit)),u)
        assert y.shape==(len(t),1) and np.isfinite(y).all()
        d = rich.select_record(t,u,q,PHYSICS,"residual",True,n=256)
        out = rich.train_branch([d,d],[d],epochs=1)
        preds = rich.predict(t,u,q[t<1e9],dict(physics=PHYSICS,residual=out),"residual")
        assert preds.shape==(len(t),3) and np.isfinite(preds).all()
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("score",[metrics,aggregate])
def test_unpaired_and_nonfinite_rejected(score):
    with pytest.raises(ValueError):
        score([dict(physics=np.zeros(8),residual=np.ones(4))])
    with pytest.raises(ValueError):
        score([dict(physics=np.array([np.nan]))])
    with pytest.raises(ValueError):
        score([])
