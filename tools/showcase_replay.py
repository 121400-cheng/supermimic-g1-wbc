"""Recover complete 500 Hz poses using the exact scores and policy settings of the saved evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cpp_deploy.run_sil import Profile, sha
from tools.paired_campaign import flags

POLICIES = ("initial", "control", "robust")

# The Chinese narration and scoreboard describe these two recorded campaigns.
SCORES_SHA = "bed4213a30bd98f10139f153cc1e4374e45409824f89cde9a85121c8185caf3d"
PAIRS_SHA = "1de74391c18a18c7a66f602610ace6f35ff54023d0a1f8c5060d3f86e2a34934"


def verify_pose(pose, log):
  if not len(log) or pose.shape != (len(log)+1, 37) or not np.isfinite(pose).all():
    raise ValueError("Expected a full 36-coordinate trajectory including the initial state")
  if (not np.allclose(pose[:,0], np.arange(len(pose))/500., atol=1e-8, rtol=0)
      or not np.allclose(pose[1:,0], log["t"], atol=1e-8, rtol=0)):
    raise ValueError("Bad physics timeline")
  if not np.allclose(np.linalg.norm(pose[:,4:8], axis=1),1,atol=1e-6,rtol=0):
    raise ValueError("Invalid floating base")
  for i, key in enumerate(("x", "y", "z_pelvis")):
    if not np.allclose(pose[1:,1+i], log[key], atol=1e-7, rtol=0):
      raise ValueError(f"{key} does not match the original recording")


def check_stair_source(stairs, expected_model):
  from tools.stairs import read_data, diagnose

  stage = stairs/"h5_x105_w34.mjb"
  csv_path = stairs/"h5_x105_w34_v65_robust_p73_d0.csv"
  source = json.loads((stairs/"summary.json").read_bytes())
  entry, = [row for row in source["episodes"] if row["csv"] == csv_path.name]
  if (not source["complete"] or source["scenes"][stage.name] != sha(stage)
      or source["models"]["robust"]["sha256"] != expected_model
      or entry["csv_sha256"] != sha(csv_path)):
    raise ValueError("Changed stair evidence")
  metrics = diagnose(read_data(csv_path), 1.05, .34, .05, 3100)
  if not entry["completed"] or not metrics["completed"] or metrics["end_s"] != 6.2:
    raise ValueError("Stair recording must finish on upper platform")
  return stage, csv_path


def record(source, build, out, stairs=None):
  import mujoco
  from mujoco_deploy_utils import build_deploy_scene

  learned = source / "learned_final"
  campaign = source / "reproduced"
  report = json.loads((learned/"report.json").read_bytes())
  full = json.loads((campaign/"summary.json").read_bytes())
  if (not full["complete"] or sha(learned/"scores.csv") != report["scores_sha256"]
      or sha(campaign/"pairs.csv") != full["results_sha256"]):
    raise ValueError("Changed evaluation results")
  if report["scores_sha256"] != SCORES_SHA or full["results_sha256"] != PAIRS_SHA:
    raise ValueError("The fixed exhibition captions require the original trial sets")
  out.mkdir(parents=True)
  info = dict(physics_hz=500, mujoco=mujoco.__version__, binary_sha256=sha(build/"g1_cpp_sim"),
              library_sha256=sha(build/"libg1_controller.so"), clips={})
  scenes = {"flat":(0,0,report["courses"]["0"]), "gap":(.21,.15,report["courses"]["2"]),
            "mask":(.23,.10,full["scenes"]["1"])}
  for scene, (width,offset,meta) in scenes.items():
    model = build_deploy_scene("gap_28cm",width,gap_offset=offset) if width else build_deploy_scene("flat")
    path = out/(scene+".mjb")
    mujoco.mj_saveModel(model,str(path),None)
    if sha(path) != meta["sha256"] or model.nq != 36:
      raise ValueError(f"Unexpected compiled scene {scene}")

  def one(label, scene, mode, vx, seconds, options, prior):
    model = learned/mode/"perceptive.onnx"
    if sha(model)!=report["models"][mode]["sha256"]:
      raise ValueError(f"Changed weights for {mode}")
    with tempfile.TemporaryDirectory() as temp:
      binary = Path(temp)/"state.bin"
      telemetry = Path(temp)/"log.csv"
      args = [build/"g1_cpp_sim",out/(scene+".mjb"),model,learned/(mode+".txt"),str(seconds),
              str(vx),"0","0","0.73",telemetry,*options,"--pose-log",binary]
      subprocess.run(args,check=True,stdout=subprocess.PIPE)
      if sha(telemetry) != prior["csv_sha256"]:
        raise ValueError(f"{label} does not reproduce the evaluated CSV")
      log = np.genfromtxt(telemetry,names=True,delimiter=",",ndmin=1)
      pose = np.fromfile(binary,dtype="<f8").reshape(-1,37)
      verify_pose(pose,log)
      path = out/(label+".npz")
      np.savez_compressed(path,qpos=pose[:,1:],time=pose[:,0],telemetry=log)
      contact = np.flatnonzero(log["left_wall"]+log["right_wall"])
      info["clips"][label] = dict(scene=scene, policy=mode, policy_sha256=sha(model), input_flags=options,
                                 command=[vx,0,0,.73], expected_s=seconds, seconds=len(log)/500,
                                 gaps=scenes[scene][2].get("gaps",[]), mjb_sha256=scenes[scene][2]["sha256"],
                                 trace_sha256=sha(path), prior=prior,
                                 wall_first_s=float(log["t"][contact[0]]) if len(contact) else None)
      print(label,len(log),prior["passed"],"matched",flush=True)

  with (learned/"scores.csv").open() as f:
    scores = list(csv.DictReader(f))
  for scene,course,name in (("flat","0","clean"),("gap","2","occlusion")):
    for mode in (POLICIES if scene=="gap" else ("robust",)):
      prior, = [r for r in scores if (r["model"],r["course"],r["profile"],r["seed"])==(mode,course,name,"51001")]
      profile = Profile() if scene=="flat" else Profile(sensor_ms=4,actuator_ms=4,scan_ms=40,dropout=True,noise=True)
      options = [*profile.flags(51001),*report["frontend"]]
      if scene=="gap":
        options.append("--occluded")
      one(scene+"_"+mode,scene,mode,.75 if scene=="flat" else .80,6 if scene=="flat" else 7,options,prior)
  with (campaign/"pairs.csv").open() as f:
    pair = [r for r in csv.DictReader(f) if r["pair"]=="313"]
  if len(pair)!=2 or full["models"]["perceptive"]!=report["models"]["initial"]["sha256"]:
    raise ValueError("Unexpected paired evidence")
  for row in pair:
    case=full["plan"][313]
    arm=int(row["treatment"])
    one("mask_"+str(arm),"mask","initial",case["vx"],case["seconds"],flags(case,arm),row)
  if stairs:
    stage,csv_path=check_stair_source(stairs,report["models"]["robust"]["sha256"])
    shutil.copyfile(stage, out/"stairs.mjb")
    scenes["stairs"]=(0,0,{"sha256":sha(stage)})
    one("stairs_robust","stairs","robust",.65,6.2,["--imu-heading","--sensor-ms","0","--actuator-ms","0"],
        dict(csv=csv_path.name,csv_sha256=sha(csv_path),passed="1",condition="5 x 5 cm, 34 cm treads"))
  (out/"index.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--source",type=Path,default=Path("runs/g1_next"))
  p.add_argument("--build",type=Path,required=True)
  p.add_argument("--out",type=Path,required=True)
  p.add_argument("--stairs",type=Path)
  args=p.parse_args()
  record(args.source,args.build.resolve(),args.out,args.stairs)
