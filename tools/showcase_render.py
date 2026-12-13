"""Render the recorded MuJoCo configurations. The set dressing is visual only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "3")

import mujoco as mj
import numpy as np
from PIL import Image

# label -> trajectory, output width, height, camera style
SHOTS = {
    "stride": ("flat_robust", 1280, 560, "tracking"),
    "stairs": ("stairs_robust", 1280, 560, "stairs"),
    "crossing": ("gap_control", 1280, 560, "tracking"),
    "original": ("gap_initial", 422, 414, "triple"),
    "control": ("gap_control", 422, 414, "triple"),
    "robust": ("gap_robust", 422, 414, "triple"),
    "missing": ("mask_0", 636, 422, "pair"),
    "retained": ("mask_1", 636, 422, "pair"),
}
FPS = 25


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_index(frame, n):
  return min(frame * (500//FPS), n-1)


def set_design(model):
  # Keep all original mesh geometry and body poses. Only recolor the display copy.
  model.vis.global_.fovy = 34
  model.vis.quality.shadowsize = 2048
  model.vis.quality.offsamples = 2
  model.vis.headlight.ambient[:] = [.38,.40,.44]
  model.vis.headlight.diffuse[:] = [.48,.47,.44]
  model.vis.headlight.specular[:] = [.08,.09,.10]
  # A flat plane has no finite length, so its extent is just the robot.
  # Specify fog in metres for that scene, keeping the robot out of the fog.
  scale = max(1., 9.34 / model.stat.extent)
  model.vis.map.fogstart = .40 * scale
  model.vis.map.fogend = 1.95 * scale
  model.vis.rgba.fog[:] = [.12,.19,.26,1]
  for i in range(model.nmat):
    mat=model.mat(i)
    if mat.name.endswith("silver"):
      mat.rgba[:3]=[.79,.83,.87]
      mat.specular[0]=.4
      mat.shininess[0]=.55
    if mat.name.endswith("black"):
      mat.rgba[:3]=[.095,.115,.145]
      mat.specular[0]=.45
  for i in range(model.ngeom):
    g=model.geom(i)
    if not g.name or g.name.startswith("robot/"):
      continue
    g.matid[0]=-1
    if g.name=="terrain" and g.pos[2]<-.5:
      g.rgba[:]=[.065,.088,.12,1]
    elif g.name.startswith("arch_up"):
      g.rgba[:]=[.30,.385,.48,1]
    else:
      g.rgba[:]=[.265,.355,.445,1]


def stage(name, gaps):
  items=[]
  def box(center,half,color,theta=0):
    c,s=math.cos(theta),math.sin(theta)
    items.append((np.array(center,dtype=np.float64), np.array(half,dtype=np.float64),
                  np.array([c,-s,0,s,c,0,0,0,1],dtype=np.float64), np.array([*color,1],dtype=np.float32)))
  # Back wall, inset modules, illuminated seams and distance markers.
  box([2,4.9,2.1],[30,.055,4.0],[.065,.11,.17])
  if name == "flat":
    box([-7,0,2.1],[.055,12,4.0],[.115,.175,.235])
    for z in (.085, 2.32):
      box([-6.94,0,z],[.015,12,.021],[.21,.71,.82])
  for i in range(-10,12):
    x=i*1.6
    box([x,4.81,1.94],[.79,.045,2.18],[.115,.175,.235] if i%2 else [.105,.162,.221])
    box([x,4.743,.085],[.787,.014,.021],[.21,.71,.82])
    box([x,4.746,2.32],[.78,.017,.021],[.64,.84,.91])
    if i%3==0:
      box([x-.68,4.73,1.17],[.021,.014,.87],[.22,.45,.53])
  box([1,3.1,-.82],[22,1.58,.67],[.105,.157,.214])
  for i in range(-8,19):
    box([i*.66,1.56,-.1],[.012,.012,.36],[.26,.39,.46])
  box([2,1.56,.255],[16,.015,.017],[.295,.405,.48])
  if name=="gap" or name=="mask":
    lanes=[(-.95,gaps[0][0],0.),(gaps[0][1],gaps[1][0],0.),(gaps[1][1],7.9,0.)]
  elif name=="stairs":
    lanes=[(-3,1.05,0.)]+[(1.05+i*.34,1.05+(i+1)*.34,.05*(i+1)) for i in range(5)]+[(2.75,7.7,.25)]
  else:
    lanes=[(-4,10,0.)]
  for left,right,z in lanes:
    size=(right-left)/2
    center=(left+right)/2
    for y in (-1.17,-.64,.64,1.17):
      box([center,y,z+.001],[size,.0025,.001],[.20,.28,.36])
    for y in (-.86,.86):
      box([center,y,z+.0015],[size,.014,.001],[.095,.78,.78])
      box([center,y+.038,z+.0015],[size,.003,.001],[.54,.79,.84])
    for tick in range(math.ceil(left*4),math.ceil(right*4)):
      x=tick/4
      box([x,-.97,z+.002],[.006,.06 if tick%4==0 else .027,.001],[.68,.77,.83])
      if tick%2==0:
        box([x,0,z+.0006],[.002,1.35,.0005],[.215,.293,.38])
    if name=="stairs" and .01<z and left<2.74:
      box([left+.011,0,z+.002],[.010,1.39,.001],[.99,.64,.20])
  for near,far in gaps:
    for x,sign in [(near,-1),(far,1)]:
      box([x+.016*sign,0,.002],[.016,1.49,.0015],[.995,.58,.13])
      box([x-.001*sign,0,-.021],[.001,1.49,.021],[.90,.4,.11])
      for y in (-1.16,1.16):
        for j in range(6):
          box([x+.065*sign,y+(j-2.5)*.071,.002],[.034,.014,.001],[.98,.57,.15],.48)
  return items


def decorate(scene, props):
  for center,half,mat,color in props:
    if scene.ngeom>=scene.maxgeom:
      raise ValueError("Scene geometry buffer too small")
    g=scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,half,center,mat,color)
    g.category=mj.mjtCatBit.mjCAT_DECOR
    scene.ngeom+=1


def camera(style, label, t, x, y):
  cam=mj.MjvCamera()
  u=t/7
  cam.azimuth=110
  cam.elevation=-11
  cam.distance=3.15
  lookahead=.41
  height=.668
  if label=="stride":
    cam.azimuth=151-47*(.5-.5*math.cos(math.pi*t/6))
    cam.elevation=-8-7*u
    cam.distance=3.48-.35*u
    lookahead=.19+.26*u
  elif style=="stairs":
    cam.azimuth=111-12*u
    cam.distance=3.38
    height+=.25*np.clip((x-.79)/1.83,0,1)
  elif style=="triple":
    cam.azimuth=103
    cam.distance=3.36
    lookahead=.10
  elif style=="pair":
    cam.azimuth=108
    cam.distance=3.43
    lookahead=.21
  else:
    cam.azimuth=112-18*math.sin(u*math.pi)
    cam.elevation=-13-3*math.sin(u*math.pi)
    cam.distance=3.20+.19*math.sin(u*math.pi)
  cam.lookat[:]=[x+lookahead,y*.68,height]
  return cam


def render(task):
  source, dest, label, samples = task
  name,width,height,style=SHOTS[label]
  info=json.loads((source/"index.json").read_bytes())["clips"][name]
  scene=source/(info["scene"]+".mjb")
  trace=source/(name+".npz")
  if digest(scene)!=info["mjb_sha256"] or digest(trace)!=info["trace_sha256"]:
    raise ValueError(f"Changed input for {label}")
  model=mj.MjModel.from_binary_path(str(scene))
  set_design(model)
  with np.load(trace,allow_pickle=False) as data:
    q=data["qpos"]
  d=mj.MjData(model)
  opt=mj.MjvOption()
  opt.geomgroup[3:]=0
  opt.sitegroup[:]=0
  props=stage(info["scene"],info["gaps"])
  count=math.ceil(info["seconds"]*FPS)
  folder=dest/label
  folder.mkdir(exist_ok=True,parents=True)
  frames=[min(round(s*FPS),count-1) for s in samples] if samples else range(count)
  with mj.Renderer(model,height=height,width=width,max_geom=1400) as r:
    for frame in frames:
      i=pose_index(frame,len(q))
      if frame==count-1:
        i=len(q)-1
      d.qpos[:]=q[i]
      mj.mj_forward(model,d)
      x,y=q[max(i-85,0):i+86,:2].mean(axis=0)
      cam=camera(style,label,i/500,x,y)
      r.update_scene(d,camera=cam,scene_option=opt)
      r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
      r.scene.flags[mj.mjtRndFlag.mjRND_FOG]=1
      decorate(r.scene,props)
      pixels=r.render()
      Image.fromarray(pixels).save(folder/f"{frame:04d}.jpg",quality=96,subsampling=0)
  print(label,len(frames),flush=True)


if __name__=="__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source",type=Path)
  parser.add_argument("dest",type=Path)
  parser.add_argument("--labels",nargs="+",choices=SHOTS,default=list(SHOTS))
  parser.add_argument("--samples",nargs="+",type=float,help="Preview at these seconds")
  parser.add_argument("--jobs",type=int,default=3)
  args=parser.parse_args()
  tasks=[(args.source,args.dest,label,args.samples) for label in args.labels]
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    list(pool.map(render,tasks))
