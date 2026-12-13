"""G1 causal stance predictor and bounded sagittal landing correction for offline SIL."""
from __future__ import annotations

import torch
from torch import nn

HORIZON_MS = 100
LOAD_N = 20.
PHASE_INPUT = 4 * (6+12*3) + 1 + 9
# Offsets in the yaw-aligned 7 x 9 G1 height scan, 17.5 cm longitudinal pitch.
PITCH = .175
JOINT_BOUND_RAD = .14


def features(obs: torch.Tensor) -> torch.Tensor:
    """One shared network views each foot in its own mirrored frame, without a world position."""
    gravity = obs[:,:30].reshape(-1,10,3)
    gyro = obs[:,30:60].reshape(-1,10,3)
    legs = [obs[:,i:i+290].reshape(-1,10,29)[:,:,:12] for i in (60,350,640)]
    frame = torch.cat([gravity,gyro,*legs],dim=2)
    current = torch.stack([frame[:,i] for i in (2,6,8,9)],dim=1)
    # Gravity is a polar vector, angular velocity is axial under lateral reflection.
    mirror = [1,-1,1, -1,1,-1] + [1,-1,-1,1,1,-1]*6
    order = list(range(6))
    for i in (6,18,30):
        order.extend(range(i+6,i+12))
        order.extend(range(i,i+6))
    reflected = current[:,:,order] * current.new_tensor(mirror)
    local = torch.stack([current.flatten(1),reflected.flatten(1)],dim=1)
    profile = obs[:,934:].reshape(-1,7,9)[:,1:6].mean(1)
    shared = torch.cat([obs[:,930:931],profile],dim=1)
    return torch.cat([local,torch.stack([shared,shared],dim=1)],dim=2)


class PhaseModel(nn.Module):
    """Outputs [x, z, x+100, z+100, P(load), P(load+100)] per foot, x wrt current pelvis."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(PHASE_INPUT))
        self.register_buffer("spread",torch.ones(PHASE_INPUT))
        self.register_buffer("units",torch.tensor([.20,.08,.20,.08]))
        self.net = nn.Sequential(nn.Linear(PHASE_INPUT,128),nn.SiLU(),
                                 nn.Linear(128,96),nn.SiLU(),nn.Linear(96,6))

    def logits(self,x):
        return self.net(((x-self.center)/self.spread).clamp(-6.,6.))

    def decode(self,p):
        return torch.cat([p[...,:4]*self.units, p[...,4:].sigmoid()],dim=-1)

    def forward(self,obs):
        return self.decode(self.logits(features(obs)))


def bounds(scan):
    """Cell-midpoint estimate. Suppress partial far banks and disconnected depressions."""
    stripe = scan.reshape(-1,7,9)[:,1:6]
    low = (stripe < -.38).float().sum(1) >= 3
    deck = (stripe > -.18).float().sum(1) >= 3
    k = scan.new_tensor([0.,1.,2.,3.,4.,5.,6.,7.,8.])
    first = torch.where(low,k,9.).amin(1,keepdim=True)
    last = torch.where(low,k,-1.).amax(1,keepdim=True)
    count = low.float().sum(1,keepdim=True)
    far_support = (deck & (k == last+1.)).float().amax(1,keepdim=True)>0.
    # A truncated near side is allowed for the trailing leg. The exit must remain visible.
    valid = ((count >= 1.) & (count <= 3.) & (last-first+1. == count) & far_support)
    return valid, (first-.5)*PITCH-.30, (last+.5)*PITCH-.30


def corrections(phase, scan, cmd, lift_gain, reach_gain):
    """Plan an interior deck target for an advancing free foot, without moving a loaded foot."""
    valid, near, far = bounds(scan)
    x,z,xf,zf,p,pf = phase.unbind(-1)
    upright = (cmd[:,0:1]>.34) & (cmd[:,0:1]<1.18) & (cmd[:,1:2].abs()<.25) & (cmd[:,3:4]>.64)
    # Do not react to a distant opening or a depression already behind the swinging foot.
    free = ((.40-p)/.30).clamp(0.,1.)
    moving = ((xf-x-.025)/.085).clamp(0.,1.)
    approach = ((xf-near+.12)/.15).clamp(0.,1.) * ((far+.08-x)/.13).clamp(0.,1.)
    active = (valid & upright).float()*free*moving*approach
    # Bend a leg only when its forecast is low near a lip. Avoid extra lift at an imminent touchdown.
    over = ((far+.10-xf)/.12).clamp(0.,1.)
    low = ((.10-zf)/.085).clamp(0.,1.)
    lift = lift_gain * active * over * low * (1.-.65*pf)
    # Project the forecast onto the nearer supporting bank with toe/heel margins.
    # Commit to the far deck once already over the near lip. Never pull a foot back over the void.
    committed = (x>=near) | (xf >= (near+far)*.5)
    goal = torch.where(committed,torch.maximum(xf,far+.060),torch.minimum(xf,near-.070))
    landing = ((pf-.08)/.48).clamp(0.,1.)
    # A shortfall while crossing needs early forward reach even before contact becomes likely.
    weight = torch.where(committed,.55+.45*landing,landing)
    reach = reach_gain * active * weight * ((goal-xf)/.10).clamp(-1.,1.)
    target = torch.where(reach.abs()>1.e-6,goal,torch.zeros_like(goal))
    return target,lift,reach


def leg_delta(lift,reach):
    """Small-angle hip/knee/ankle pitch bias. Keep the total pitch offset zero."""
    zero = torch.zeros_like(lift)
    hip = -.5*lift-reach
    ankle = -.5*lift+reach
    legs = torch.stack((hip,zero,zero,lift,ankle,zero),dim=-1).flatten(1)
    return torch.cat((legs,legs[:,:1].expand(-1,17)*0.),dim=1)


class StepPolicy(nn.Module):
    """Keep the original policy graph and interface. Only the six leg pitch outputs can change."""
    input_size = 997

    def __init__(self,base,predictor,scale,lift_gain,reach_gain):
        super().__init__()
        if not (0. <= lift_gain <= JOINT_BOUND_RAD and 0. <= reach_gain <= .07):
            raise ValueError("Out of range correction")
        scale = torch.as_tensor(scale,dtype=torch.float32)
        if scale.shape != (29,) or not torch.isfinite(scale).all() or not (scale>0).all():
            raise ValueError("Invalid G1 scale")
        self.base = base.eval().requires_grad_(False)
        self.predictor = predictor.eval().requires_grad_(False)
        self.register_buffer("scale",scale)
        self.lift_gain = float(lift_gain)
        self.reach_gain = float(reach_gain)

    def diagnose(self,obs):
        base = self.base(obs)
        phase = self.predictor(obs)
        target,lift,reach = corrections(phase,obs[:,934:],obs[:,930:934],self.lift_gain,self.reach_gain)
        delta = leg_delta(lift,reach)
        return dict(base=base,action=base+delta/self.scale,phase=phase,target_x=target,
                    lift_rad=lift,reach_rad=reach,delta_rad=delta)

    def forward(self,obs):
        return self.diagnose(obs)["action"]
