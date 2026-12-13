"""Export three fixed checkpoints and compare on the C++ simulator with the same mask-aware front end."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import onnxruntime as ort

from cpp_deploy.run_sil import Profile, run_episode, CONFIG_KEYS, model_config, sha
from tools.export_aligned import export_aligned
from tools.paired_stress import gaps_from_model


def run(root, control, robust, build, out, jobs):
  from mujoco_deploy_utils import build_deploy_scene
  import mujoco
  out.mkdir(parents=True)
  paths = {"initial": root/"perceptive_g1"/"actor_perceptive.pt", "control":control, "robust":robust}
  info = {"binary_sha256":sha(build/"g1_cpp_sim"),"library_sha256":sha(build/"libg1_controller.so"),
          "models":{}, "courses":{}, "frontend":["--feedback","--masked-scan"]}
  tasks = []
  with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=jobs) as pool:
    tmp = Path(directory)
    (tmp/"unified_flagship_g1").symlink_to((root/"unified_flagship_g1").resolve(),target_is_directory=True)
    (tmp/"perceptive_g1").mkdir()
    for mode, path in paths.items():
      shutil.copyfile(path,tmp/"perceptive_g1"/"actor_perceptive.pt")
      manifest = export_aligned(tmp, out/mode, full_precision=True)
      model = tmp/(mode+".onnx")
      shutil.copyfile(out/mode/"perceptive.onnx", model)
      if manifest["models"]["perceptive"]["checkpoint_sha256"] != sha(path):
        raise ValueError("Checkpoint changed")
      info["models"][mode] = manifest["models"]["perceptive"]
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = opts.inter_op_num_threads = 1
      session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
      dim, names, _ = model_config(session)
      if dim!=997:
        raise ValueError("Expected a 997D policy")
      meta = session.get_modelmeta().custom_metadata_map
      (out/(mode+".txt")).write_text("".join(f"{k}={meta[k]}\n" for k in ("joint_names",*CONFIG_KEYS)))
      for idx, (width, offset) in enumerate(((0,0),(.26,0),(.21,.15),(.235,-.075),(.265,.045),(.285,-.025))):
        scene = "gap" if width else "flat"
        mjb = tmp/f"{idx}.mjb"
        if not mjb.exists():
          m = build_deploy_scene("gap_28cm",width,gap_offset=offset) if width else build_deploy_scene("flat")
          mujoco.mj_saveModel(m,str(mjb),None)
          info["courses"][idx] = dict(width=width,offset=offset,sha256=sha(mjb),
                                      gaps=gaps_from_model(m) if width else [])
        gaps = info["courses"][idx]["gaps"]
        for label, seed, profile in [
          ("clean",51001,Profile()), ("delay",51001,Profile(sensor_ms=8,actuator_ms=8,scan_ms=20)),
          *[("occlusion",s,Profile(sensor_ms=4,actuator_ms=4,scan_ms=40,dropout=True,noise=True))
            for s in (51001,51007,51023)]]:
          tasks.append((idx,model,names,scene,mjb,label,seed,profile,gaps))
    def evaluate(task):
      idx,model,names,scene,mjb,label,seed,profile,gaps=task
      flags=info["frontend"] + (["--occluded"] if profile.dropout else [])
      row=run_episode(build,out,model,names,scene,mjb,label,seed,False,controller=flags,
                      profile=profile,gaps=gaps,prefix=f"{idx}_")
      return dict(model=model.stem,course=idx,scene=scene,profile=label,seed=seed,
                  passed=int(row["passed"]),fall=int(row["fall"]),stop=int(row["stop"]),
                  completed=int(row["completed"]),wall=int(bool(row.get("wall_contact_feet"))),
                  clean=int(row["passed"] and not row.get("wall_contact_feet") and not row.get("pit_contact_feet")),
                  x=row["end_x_m"],max_y=row["max_lateral_m"],mean_vx=row["mean_vx_after_1s"],
                  csv_sha256=row["csv_sha256"])
    rows=list(pool.map(evaluate,tasks))
  with (out/"scores.csv").open("x",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  info["scores_sha256"]=sha(out/"scores.csv")
  info["stats"]={}
  for mode in paths:
    for scene in ("flat","gap"):
      trials=[r for r in rows if r["model"]==mode and r["scene"]==scene]
      counts={k:sum(r[k] for r in trials) for k in ("passed","clean","fall","completed","wall","stop")}
      info["stats"][mode+"_"+scene]=dict(count=len(trials),**counts)
      print(mode,scene,len(trials),counts)
  (out/"report.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  for flag in ("checkpoint-root","control","robust","build-dir","output-dir"):
    parser.add_argument("--"+flag,type=Path,required=True)
  parser.add_argument("--jobs",type=int,default=4)
  args=parser.parse_args()
  run(args.checkpoint_root,args.control,args.robust,args.build_dir.resolve(),args.output_dir,args.jobs)
