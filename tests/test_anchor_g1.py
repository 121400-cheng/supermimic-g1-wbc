"""No network, PyArrow or real files are required for these checks."""
import hashlib

import numpy as np
import pytest

from tools.fetch_anchor_g1 import recordings, verify
from tools.fit_anchor_g1 import JOINTS, SIGNALS, LAGS_MS, causal_indices, fit, response, split, wide
from tools.check_anchor_transfer import evaluate_trial


def test_manifests_disjoint_and_frozen_split():
  multi = [r["path"] for _,r in recordings()]
  independent = [r["path"] for _,r in recordings(single=True)]
  assert len(set(multi)) == 15 and len(set(independent)) == 18
  assert set(multi).isdisjoint(independent)
  assert [sum(split(n)==s for n in multi) for s in ("train","validation","test")] == [8,2,5]
  assert all("-pose-c-" in p for p in multi if split(p) == "test")
  assert all("-wave-chirp-" in p for p in multi if split(p) == "validation")


def test_tampered_record_rejected(tmp_path):
  path = tmp_path/"mock"
  data = b"123"
  path.write_bytes(data)
  item = {"size":3, "sha256":hashlib.sha256(data).hexdigest()}
  verify(path,item)
  path.write_bytes(b"124")
  with pytest.raises(ValueError):
    verify(path,item)


def test_timestamped_scalars_must_match_by_name_and_clock():
  names=[j+"/"+f for j in JOINTS for f in SIGNALS][::-1]
  t=np.repeat([100,110,120],len(names))
  ids=np.tile(np.arange(len(names)),3)
  values=np.array([1. if n.endswith("actual_q") else -1. if n.endswith("position_error") else 0.
                   for n in names]*3)
  times,data=wide(t,ids,names,values)
  assert times.tolist()==[0,10,20] and data.shape==(3,6,5)
  assert np.all(data[:,:,1]==1)
  with pytest.raises(ValueError):
    wide(t[:-1],ids[:-1],names,values[:-1])
  altered=t.copy()
  altered[0]+=1
  with pytest.raises(ValueError):
    wide(altered,ids,names,values)
  altered=ids.copy()
  altered[1]=altered[0]
  with pytest.raises(ValueError):
    wide(t,altered,names,values)
  values[-1]=np.nan
  with pytest.raises(ValueError):
    wide(t,ids,names,values)


def test_irregular_clock_never_looks_forward():
  rng=np.random.default_rng(811)
  t=np.cumsum(rng.integers(1_000_000,3_000_000,2000))
  idx=causal_indices(t)
  query=t[idx[:,0],None]-LAGS_MS*1_000_000
  assert np.all(t[idx]<=query)
  assert np.all(t[idx[:,1:]+1]>query[:,1:])
  t[100]=t[99]
  with pytest.raises(ValueError):
    causal_indices(t)


def test_fitted_shift_and_torque_regression_on_synthetic_data():
  rng=np.random.default_rng(173)
  def part():
    x=rng.normal(size=(800,len(LAGS_MS)))
    q=x[:,4]+0.02
    v=rng.normal(size=len(x))
    return x,q,v,15*(x[:,0]-q)-.7*v+.01
  params=fit(part(),part())
  assert params["shift_ms"]==40
  np.testing.assert_allclose(params["tau_regression"],[15,.7,.01],atol=1e-9)
  x,q,*_=part()
  assert np.max(abs(response(x,params)-q))<.01
  assert abs(sum(params["taps"])-1)<1e-10


def test_no_future_information_in_offset_estimate():
  t=np.arange(1500,dtype=np.int64)*2_000_000
  s=np.zeros((len(t),5))
  params=dict(shift_ms=0,shift_offset=0,taps=[1.]+[0.]*(len(LAGS_MS)-1),
              offset=0,tau_regression=[0.,0.,0.],tau_constant=0)
  s[:,1]=.1
  trial=evaluate_trial(t,s,params)
  s[t>=1_000_000_000,1]+=.7
  changed=evaluate_trial(t,s,params)
  assert changed["fir_offset"]==trial["fir_offset"]
  assert trial["fir_adapted"]<1e-12 and changed["fir_adapted"]==pytest.approx(.7)
