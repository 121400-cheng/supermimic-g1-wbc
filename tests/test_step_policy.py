"""Independent checks for the causal predictor, corrections and training protocol."""
import numpy as np
import pytest
import torch

from step_policy import (PHASE_INPUT, PhaseModel, StepPolicy, bounds, corrections, features, leg_delta)
from tools.train_step import classification, objective, train


def scan(*columns):
    grid = torch.zeros(1,7,9)
    grid[:,:,list(columns)] = -.6
    return grid.flatten(1)


def test_features_are_mirrored_and_ignore_global_pose():
    obs = torch.zeros(2,997)
    # Latest q and gyro, including a roll sign reversal for the right leg.
    obs[:,60+9*29+7] = 3
    obs[:,30+9*3] = 2
    obs[:,930] = .83
    obs[1,60+9*29+12:60+10*29] = 15
    obs[1,931:934] = 34
    x = features(obs)
    assert x.shape==(2,2,PHASE_INPUT)
    assert torch.equal(x[0],x[1])
    assert x[0,1,3*42+7]==-3 and x[0,0,3*42+13]==3
    assert x[0,1,3*42+3]==-2
    assert torch.all(x[:,:,-10]==.83)


@pytest.mark.parametrize("cells,valid",[((),False),((8,),False),((1,3),False),((0,1),True),
                                        ((3,4),True),((0,1,2,3),False)])
def test_bank_visibility(cells,valid):
    active,near,far = bounds(scan(*cells))
    assert active.item()==valid
    if valid:
        assert near.item()==pytest.approx(-.30+(cells[0]-.5)*.175)
        assert far.item()==pytest.approx(-.30+(cells[-1]+.5)*.175)
    incomplete = scan(*cells).reshape(7,9)
    incomplete[3:] = 0
    assert not bounds(incomplete.flatten()[None])[0].item()


def test_swing_only_and_both_banks():
    cmd = torch.tensor([[.8,0,0,.73]])
    # Near and far edges at 0.1375 m and 0.3125 m.
    phase = torch.tensor([[[.14,.03,.24,.04,.01,.5],[.0,.04,.10,.02,.05,.6]]])
    target,lift,reach = corrections(phase,scan(3),cmd,.14,.07)
    assert target[0].tolist()==pytest.approx([.3725,.0675])
    assert reach[0,0]>0>reach[0,1] and (lift>0).all()
    delta = leg_delta(lift,reach)
    assert delta.shape==(1,29)
    assert not delta[:,12:].any()
    assert torch.allclose(delta[:,:12].reshape(1,2,6).sum(-1),torch.zeros(1,2))
    assert float(delta.abs().max())<=.140001
    for k in ("stance","idle","reverse","masked"):
        x,c,s = phase.clone(),cmd.clone(),scan(3)
        if k=="stance":
            x[:,:,4] = .40
        if k=="idle":
            c[:,0] = 0.
        if k=="reverse":
            x[:,:,2] = x[:,:,0]-.02
        if k=="masked":
            s.zero_()
        assert not any(t.any() for t in corrections(x,s,c,.14,.07))


def test_step_restores_exact_base_and_validates_units():
    base = torch.nn.Linear(997,29)
    for gain,scale in ((.141,torch.ones(29)),(.05,torch.zeros(29)),(.06,torch.ones(28))):
        with pytest.raises(ValueError):
            StepPolicy(base,PhaseModel(),scale,gain,.01)
    p = StepPolicy(base,PhaseModel(),torch.ones(29),.10,.02)
    x = torch.randn(3,997)
    x[:,934:] = 0.
    assert torch.equal(p(x),base(x))
    assert not any(param.requires_grad for param in p.parameters())


def toy():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(23,2,PHASE_INPUT,generator=rng)
    y = torch.rand(23,2,6,generator=rng)
    y[...,4:] = y[...,4:]>=.5
    return x,y,torch.arange(23)%3


def test_stair_z_is_not_a_supervision_signal():
    x,y,s = toy()
    m = PhaseModel()
    original = objective(m,x,y,s)
    y[s==2,:,1] += 10
    y[s==2,:,3] += 10
    assert torch.equal(objective(m,x,y,s),original)
    y[s==0,:,3] += 10
    assert objective(m,x,y,s)>original
    t = torch.ones(3)
    assert classification(t,t)["balanced_accuracy"] is None


def test_resume_preserves_updates_and_refuses_different_source(tmp_path):
    x,y,s = toy()
    # Force several shuffle batches.
    train_set = x.repeat(35,1,1),y.repeat(35,1,1),s.repeat(35)
    data = {"regression":train_set,"holdout":(x,y,s)}
    train(tmp_path/"part",data,777,"A",1)
    with pytest.raises(ValueError):
        train(tmp_path/"part",data,777,"B",2,True)
    a = train(tmp_path/"part",data,777,"A",2,True)
    b = train(tmp_path/"full",data,777,"A",2)
    assert a["last"]==b["last"] and a["validation"]==b["validation"]
    state = [torch.load(tmp_path/k/"phase.pt",weights_only=True)["model"] for k in ("full","part")]
    assert all(torch.equal(v,state[1][k]) for k,v in state[0].items())


def test_onnx_contains_data_dependent_corrections(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from tools.export_step import graph,session

    predictor = PhaseModel()
    with torch.no_grad():
        for w in predictor.parameters():
            w.zero_()
        predictor.net[-1].bias.copy_(torch.tensor([.7,.4,1.2,.5,-6.,1.]))
    model = StepPolicy(torch.nn.Linear(997,29),predictor,torch.ones(29),.10,.03)
    file = tmp_path/"m.onnx"
    file.write_bytes(graph(model,{}))
    sess = session(file)
    for cells in ((),(3,),(3,5)):
        x = torch.zeros(1,997)
        x[:,930:934] = torch.tensor([.8,0,0,.73])
        x[:,934:] = scan(*cells)
        assert bool(model.diagnose(x)["delta_rad"].abs().max())==(cells==(3,))
        np.testing.assert_allclose(sess.run(None,{"obs":x.numpy()})[0],model(x).numpy(),atol=1e-6)
