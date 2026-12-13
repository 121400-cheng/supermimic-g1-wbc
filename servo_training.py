"""500 Hz G1 position servo perturbations. Offline hypotheses, never measured coefficients."""
from __future__ import annotations

import math

import numpy as np
import torch

PROFILES = ("nominal", "play", "friction", "bandwidth", "combined")
MODES = ("nominal", "randomized")
# Each episode holds the same settings for all joints. A separate generator
# makes these draws independent of the policy, transport and terrain RNGs.
GROUP = (0, 0, 1, 2, 3, 4, 4, 4)
GRID = {"play_mrad": [1., 3.], "friction_fraction": [.00125, .00375], "tau_ms": [2., 6.]}


def settings(code):
    """Decode a uniform 6-bit draw. Lower three bits vary each magnitude separately."""
    if not 0 <= code < 64:
        raise ValueError("Invalid servo draw")
    group = GROUP[code//8]
    width = GRID["play_mrad"][code & 1] * .001 if group in (1,4) else 0.
    friction = GRID["friction_fraction"][(code>>1) & 1] if group in (2,4) else 0.
    tau = GRID["tau_ms"][(code>>2) & 1] if group in (3,4) else 0.
    return group, width, friction, -math.expm1(-2./tau) if tau else 1.


def step(target, q, dq, kp, kd, limit, width, friction, alpha, reference, previous):
    """Return equivalent position control, passive load, new memory and filter correction.

    The native servo is affine and has no position clipping. Invert it once
    after torque saturation and filtering. Preserve bitwise native targets at
    zero time constant. Friction is a separate generalized load on the hinge.
    """
    ref = torch.clamp(reference, min=target-width, max=target+width)
    limited = torch.clamp(kp*(ref-q) - kd*dq, min=-limit, max=limit)
    filtered = torch.where(alpha==1., limited, previous+alpha*(limited-previous))
    equivalent = torch.where(alpha==1., ref, q+(filtered+kd*dq)/kp)
    passive = -(friction*limit)*torch.tanh(dq/.2)
    return equivalent, passive, ref, filtered, filtered-limited


def mapping(m):
    ids = np.asarray(m.actuator_trnid[:,0])
    if (m.nu!=29 or m.nv!=35 or m.nq!=36 or not np.array_equal(np.sort(ids),np.arange(1,30))
            or m.actuator_ctrllimited.any() or not m.actuator_forcelimited.all()
            or not np.all(m.actuator_gear[:,0]==1.) or m.actuator_dyntype.any()
            or m.actuator_gaintype.any() or not np.all(m.actuator_biastype==1)
            or m.actuator_trntype.any()):
        raise ValueError("Expected one native G1 position servo per hinge")
    ix = np.argsort(ids)
    kp = m.actuator_gainprm[ix,0]
    kd = -m.actuator_biasprm[ix,2]
    limit = m.actuator_forcerange[ix,1]
    if (not np.isfinite([kp,kd,limit]).all() or not np.all(kp>0) or not np.all(kd>=0)
            or not np.array_equal(m.actuator_biasprm[ix,1],-kp) or m.actuator_biasprm[:,0].any()
            or not np.all(limit>0) or not np.array_equal(-limit,m.actuator_forcerange[ix,0])):
        raise ValueError("Noninvertible PD or asymmetric saturation")
    return ix, kp, kd, limit


class ServoBank:
    """One independent filter memory per joint and environment."""

    def __init__(self, model, data, default, mode, seed):
        if mode not in MODES:
            raise ValueError("Unexpected servo mode")
        self.mode, self.data = mode, data
        order, *gains = mapping(model)
        self.order = torch.as_tensor(order,device=default.device)
        self.kp,self.kd,self.limit = [torch.as_tensor(v,device=default.device,dtype=default.dtype) for v in gains]
        self.seed = int(seed)+971003
        self.rng = torch.Generator(device=default.device).manual_seed(self.seed)
        self.table = default.new_tensor([settings(i) for i in range(64)])
        self.code = torch.zeros(len(default),device=default.device,dtype=torch.long)
        self.values = self.table[self.code]
        self.reference = default.clone()
        self.torque = torch.zeros_like(default)
        self.hist = self.code.new_zeros(64)
        self.peaks = default.new_zeros(3)
        self.ticks = 0

    def reset(self, ids, origin):
        self.reference[ids] = origin[ids]
        self.torque[ids] = 0.
        self.data.qfrc_applied[ids,6:] = 0.
        if self.mode=="randomized":
            codes = torch.randint(64, self.code[ids].shape,device=self.code.device,generator=self.rng)
            self.code[ids] = codes
            self.values[ids] = self.table[codes]

    def account(self):
        self.hist.scatter_add_(0,self.code,torch.ones_like(self.code))

    def apply(self, target):
        raw = self.data
        _, width, friction, alpha = self.values.split(1,dim=1)
        ctrl, load, self.reference, self.torque, diff = step(
            target,raw.qpos[:,7:],raw.qvel[:,6:],self.kp,self.kd,self.limit,
            width,friction,alpha,self.reference,self.torque)
        raw.qfrc_applied[:,6:].copy_(load)
        self.ticks += len(target)
        peaks = torch.stack(((self.reference-target).abs().amax(),load.abs().amax(),diff.abs().amax()))
        self.peaks = torch.maximum(self.peaks,peaks)
        return ctrl

    def report(self):
        hist = self.hist.tolist()
        counts = [0]*len(PROFILES)
        for code,count in enumerate(hist):
            counts[settings(code)[0]] += count
        if self.ticks!=10*sum(hist) or not torch.isfinite(self.peaks).all().item():
            raise RuntimeError("Incomplete servo telemetry or nonfinite commands")
        return dict(schema=1,mode=self.mode,seed=self.seed,policy_samples=sum(hist),
                    physics_ticks=self.ticks,joint_ticks=29*self.ticks,profiles=list(PROFILES),
                    counts=counts,code_counts=hist,grid=GRID,
                    maxima=dict(zip(("play_rad","friction_nm","filtered_delta_nm"),self.peaks.tolist())))
