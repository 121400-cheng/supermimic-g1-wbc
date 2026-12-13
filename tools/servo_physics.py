"""Identify a causal, joint-local, effective closed-loop model on Anchor-Lab A and B.

All angular parameters refer to the recorded command/angle scale. They are
neither motor torque estimates nor gains to deploy. The solver is CPU-only.
"""

from __future__ import annotations

import math

import numpy as np

from tools.anchor_history import window

try:
    from numba import njit
except ImportError:  # Same scalar recurrence, slower on systems without Numba.
    def njit(fn):
        return fn

_NS = 1_000_000_000
_CAL_START = 200_000_000
_FIELDS = ("natural_hz", "damping_ratio", "gain", "delay_ms", "play_rad", "friction_rad")
# Scaled optimizer coordinates. Bounds are identification priors, not hardware limits.
_SCALE = np.array([4., 1., 1., 40., .02, .02])
_LOWER = np.array([.4, .12, .15, 0., 0., 0.])
_UPPER = np.array([24., 4., 1.6, 100., .025, .05])


@njit
def _simulate(t, u, hz, zeta, gain, delay_ms, play, friction):
    """Backward Euler with Coulomb sticking, split at delayed ZOH events."""
    n = len(t)
    out = np.empty(n, dtype=np.float64)
    out[0] = u[0]
    omega = 2. * math.pi * hz
    stiffness = omega * omega
    damping = 2. * zeta * omega
    lag = int(round(delay_ms * 1e6))
    event = 1
    x, v, memory = 0., 0., 0.
    now = 0
    for i in range(1, n):
        while now < t[i]:
            boundary = t[i]
            if event <= i and t[event]+lag < boundary:
                boundary = t[event]+lag
            span = boundary-now
            # Limit truncation error across unusually long gaps. No interpolation
            # through future commands. A step at the boundary acts from then on.
            if span > 0:
                parts = (span + 2_499_999) // 2_500_000
                h = span * 1e-9 / parts
                k = h * stiffness
                denom = 1. + h*damping + h*k
                for _ in range(parts):
                    trial = v + k*(gain*memory - x)
                    v = math.copysign(max(abs(trial) - k*friction, 0.), trial) / denom
                    x += h*v
            now = boundary
            if event <= i and t[event]+lag == now:
                demand = u[event]-u[0]
                memory = min(max(memory, demand-play), demand+play)
                event += 1
        out[i] = u[0]+x
    return out


def _series(t, u):
    t = np.asarray(t)
    u = np.asarray(u,dtype=np.float64)
    if (t.ndim!=1 or t.dtype!=np.int64 or not len(t) or t[0]!=0 or np.any(t[1:]<=t[:-1])
            or t.shape!=u.shape or not np.isfinite(u).all()):
        raise ValueError("Expected finite commands on an increasing int64 ns clock starting at 0")
    return np.ascontiguousarray(t), np.ascontiguousarray(u)


def _prefix(t,prefix_q):
    prefix = np.asarray(prefix_q,dtype=np.float64)
    a,b = int(np.searchsorted(t,_CAL_START)),int(np.searchsorted(t,_NS))
    if a>=b or prefix.shape!=(b,) or not np.isfinite(prefix).all():
        raise ValueError("Pass exactly the q samples before 1 second including calibration at 0.2–1 s")
    return a,b,prefix[a:b]


def _coefficients(params):
    if "selected" in params:
        if params["selected"] not in ("linear","nonlinear"):
            raise ValueError("Unknown servo model")
        params = params[params["selected"]]
    x = np.asarray([params[name] for name in _FIELDS],dtype=np.float64)
    if x.shape!=(6,) or not np.isfinite(x).all() or (x<_LOWER).any() or (x>_UPPER).any():
        raise ValueError("Invalid effective servo parameters")
    return x


def predict(t, u, prefix_q, params):
    """Full position series, including startup. Accept a fit result or either model.

    The constant offset is estimated progressively during the calibration
    prefix, held fixed afterwards. No positions after the prefix are accepted.
    """
    t,u = _series(t,u)
    a,b,cal = _prefix(t,prefix_q)
    y = _simulate(t,u,*_coefficients(params))
    offset = cal-y[a:b]
    y[a:b] += np.cumsum(offset) / np.arange(1,b-a+1)
    y[b:] += offset.mean()
    return y


def _data(t,u,q):
    # Restrict before checking finite values, so held-out bursts cannot affect fit.
    t,u,q = map(np.asarray,(t,u,q))
    if t.ndim != 1 or t.shape != q.shape or t.shape != u.shape:
        raise ValueError("Trial arrays do not align")
    mask = window(t,"fit")
    rows = np.flatnonzero(mask)
    if len(rows)<100 or t[rows[0]]>=30*_NS or t[rows[-1]]<32_200_000_000:
        raise ValueError("Both identification bursts are required")
    end = rows[-1]+1
    t,u = _series(t[:end],u[:end])
    q = np.asarray(q[:end],dtype=np.float64)
    a,b,cal = _prefix(t,q[t<_NS])
    if not np.isfinite(q[rows]).all() or np.std(u[rows])<1e-6:
        raise ValueError("Nonfinite targets or unexcited identification commands")
    return t,u,a,b,cal,rows,q[rows]


def _score(data, coef):
    t,u,a,b,cal,rows,target = data
    y = _simulate(t,u,*coef)
    err = y[rows]+(cal-y[a:b]).mean()-target
    return float(np.sqrt(np.mean(err*err)))


def _identify(data, seeds, n):
    from scipy.optimize import minimize

    scale = _SCALE[:n]
    lo,hi = _LOWER[:n]/scale,_UPPER[:n]/scale
    def physical(theta):
        x = np.zeros(6)
        x[:n] = np.clip(theta*scale,_LOWER[:n],_UPPER[:n])
        return x
    def objective(theta):
        return _score(data,physical(theta))

    best = None
    for seed in seeds:
        start = np.clip(np.array(seed)[:n]/scale,lo,hi)
        # A nondegenerate initial simplex allows zero-lag and zero-width seeds.
        step = np.array([.3,.24,.15,.3,.22,.25])[:n]
        step = np.where(start+step<=hi,step,-step)
        simplex = np.vstack([start,start+np.diag(step)])
        result = minimize(objective,start,method="Nelder-Mead",bounds=list(zip(lo,hi)),
            options=dict(initial_simplex=simplex,maxfev=420,xatol=.00025,fatol=1.e-8))
        if best is None or result.fun<best.fun:
            best = result
    return physical(best.x)


def _model(coef):
    hz,zeta = coef[:2]
    # -3 dB bandwidth relative to the linear core's DC gain.
    a = 1.-2.*zeta*zeta
    bw = hz*math.sqrt(a+math.sqrt(a*a+1))
    return {**dict(zip(_FIELDS,coef.tolist())),"bandwidth_hz":float(bw)}


def fit(t_a,u_a,q_a,t_b,u_b,q_b):
    """Fit two candidates strictly on A. Use B RMSE only for the branch choice."""
    a,b = _data(t_a,u_a,q_a),_data(t_b,u_b,q_b)
    linear = _identify(a,[(2.,.75,.8,4.),(6.,1.5,.9,25.)],4)
    nonlinear = _identify(a,[linear,(*linear[:2],1.,4.,.004,.009),(4.,.6,1.,16.,.001,.012)],6)
    candidates = {"linear":linear,"nonlinear":nonlinear}
    train = {k:_score(a,x) for k,x in candidates.items()}
    validation = {k:_score(b,x) for k,x in candidates.items()}
    return dict(linear=_model(linear),nonlinear=_model(nonlinear),
        selected=min(validation,key=validation.get),validation_rmse=validation,
        fit_rmse=train,a_samples=len(a[-1]),b_samples=len(b[-1]),
        calibration_ms=[200,1000],model="delayed_zoh_second_order_play_coulomb_v1")
