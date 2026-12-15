"""Frozen paired Relay SIL campaign. Native files are staged once per scene/model to avoid repeated WSL I/O."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

from tools import eval_horizon as prior
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

SOURCE = Path("runs/g1_horizon/eval")
SOURCE_SHA = "fb715b29b9e9110111ae3f0576222210068e6820eb82330f1254188e96fa564b"
ROOT = Path("runs/g1_relay")
REVIEW = Path("review/g1-relay")
BUILD = Path("/tmp/g1_fusion_sil")
ROLES = ("lead", "horizon", "switch", "protect", "guard", "relay")
SEEDS = ("s1", "s2")
NAMES = tuple(f"{a}_{s}" for a in ROLES for s in SEEDS)
GAPS = ((207, -67, 81), (228, 135, 78), (246, -131, 83), (264, 58, 80), (273, -19, 82))
REGRESS = ("gap259_offset-155_v82_combined", "gap275_offset29_v80_clean", "gap275_offset29_v80_combined")
SCREEN = dict(references=["horizon", "lead"], min_pass_net=0, min_clean_primary_net=1,
              max_fall_net=0, max_stop_net=0, max_excess_clip_ms=0, nongap_exact=True,
              max_action_error=.0001, max_issued_correction_rad=.1401, policy_period_ms=20,
              require_no_late_calls=True, auto_promote=False)


def read(path):
    return json.loads(path.read_bytes())


def matrix():
    source = prior.matrix()
    history = source+prior.lead.matrix()+prior.fusion.matrix()+prior.step.matrix()+prior.stride.matrix()
    cases = [dict(c, split="regression") for c in source if c["case"] in REGRESS]
    templates = {(c["scene"], c["profile"]): c for c in source if not c.get("stress")}
    for i, (w, x, speed) in enumerate((*GAPS, (6, 106, 57), (0, 0, 71))):
        seed = 106901+i
        if i < len(GAPS):
            key, scene, duration = f"gap{w}_offset{x}", "gap", 7
            data = dict(width_mm=w, offset_mm=x)
        elif w:
            key, scene, duration = f"h{w}_x{x}_w32", "stairs", 6.8
            data = dict(height_cm=w, approach_cm=x, tread_cm=32)
        else:
            key, scene, duration, data = "flat_relay", "flat", 6, {}
        require(all(c["course"] != key and c["seed"] != seed for c in history), "Repeated holdout")
        for profile in ("clean", "combined"):
            template = templates[scene, profile]
            flags = template["flags"].copy()
            flags[flags.index("--seed")+1] = str(seed)
            cases.append(dict(template, **data, course=key, case=f"{key}_v{speed}_{profile}", flags=flags,
                              split="holdout", seed=seed, speed_cm_s=speed, duration_s=duration))
        cases.append(dict(prior.stride_noise.stressed(cases[-1]), stress=True, case=f"{key}_v{speed}_noise"))
    require(len({r["case"] for r in cases}) == len(cases) == 24, "Incomplete design")
    return cases


def source_docs():
    check(SOURCE/"summary.json", SOURCE_SHA)
    old = read(SOURCE/"summary.json")
    check(SOURCE/"matrix.json", old["matrix_sha256"])
    spec = read(SOURCE/"matrix.json")
    require(old["complete"] and spec["protocol"]["cases"] == prior.matrix(), "Wrong source")
    return old, spec


def model_path(root, old, name):
    if name in old["models"]:
        return SOURCE/old["models"][name]["relative_path"]
    return root/"models"/name/"perceptive.onnx"


def prepare(root, build, cache, old, spec):
    import mujoco
    import onnxruntime as ort

    folder = root/"eval"
    folder.mkdir(exist_ok=True, parents=True)
    hashes = spec["protocol"]["hashes"]
    require((mujoco.__version__, ort.__version__) == (spec["protocol"]["mujoco"], spec["protocol"]["ort"]),
            "Runtime drift")
    for name, digest in hashes.items():
        if name in prior.NATIVE:
            check(build/name, digest)
        elif name == "mujoco_deploy_utils.py":
            check(Path(name), digest)
        else:
            base = "cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools"
            check(Path(base)/name, digest)
    frozen = folder/"matrix.json"
    doc = read(frozen) if frozen.exists() else None
    protocol = dict(cases=matrix(), roles=ROLES, seeds=SEEDS, screen=SCREEN, previous=SOURCE_SHA,
                    prior_matrix=old["matrix_sha256"], evaluator=sha(Path(__file__)), control=prior.CONTROL_SHA,
                    mujoco=mujoco.__version__, ort=ort.__version__, native={k: hashes[k] for k in prior.NATIVE})
    protocol = json.loads(json.dumps(protocol))
    require(doc is None or doc["protocol"] == protocol, "Changed protocol")
    scenes = {}
    for key, c in {c["course"]: c for c in protocol["cases"]}.items():
        path = cache/(key+".mjb")
        if c["split"] == "regression":
            info = spec["scenes"][key]
            shutil.copyfile(SOURCE/path.name, path)
        elif doc:
            info = doc["scenes"][key]
            shutil.copyfile(folder/path.name, path)
        else:
            gaps = prior.step.new_scene(path, c)
            info = dict(gaps_m=[list(g) for g in gaps], sha256=sha(path))
            shutil.copyfile(path, folder/path.name)
        check(path, info["sha256"])
        prior.stride.old.validate_geometry(c, info["gaps_m"])
        scenes[key] = info
    if not doc:
        write_json(frozen, dict(protocol=protocol, scenes=scenes))
    require(read(frozen) == dict(protocol=protocol, scenes=scenes), "Changed matrix")
    return scenes, sha(frozen)


def run(root, build, names, jobs, verify=False):
    old, spec = source_docs()
    refs = {(r["actor"], r["case"]): r for r in old["episodes"] if r["case"] in REGRESS}
    folder = root/"eval"
    cases = matrix()
    with tempfile.TemporaryDirectory(prefix="relay-") as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
        cache = Path(tmp)
        scenes, digest = prepare(root, build, cache, old, spec)
        summary = folder/"summary.json"
        result = read(summary) if summary.exists() else dict(matrix_sha256=digest, models={}, episodes=[])
        require(result["matrix_sha256"] == digest and set(result["models"]) <= set(NAMES), "Invalid campaign")
        if result["episodes"]:
            prior.stride.old.audit.check_order(result["episodes"], set(result["models"]), cases)
        if verify:
            require(result["complete"] and set(result["models"]) == set(NAMES), "Incomplete campaign")
            saved = sha(summary)
        for name in NAMES:
            if not verify and name not in names:
                continue
            path = model_path(root, old, name)
            metadata = prior.fusion.metadata(path, "fusion_"+name[-2:])
            model = cache/(name+".onnx")
            shutil.copyfile(path, model)
            info = dict(sha256=sha(model), meta_sha256=prior.CONTROL_SHA)
            check(path, info["sha256"])
            if name in old["models"]:
                require(old["models"][name]["sha256"] == info["sha256"], "Changed reference")
            else:
                manifest = read(path.parent/"manifest.json")
                require(manifest["sha256"] == info["sha256"] and name == manifest["arm"]+"_"+manifest["seed"],
                        "Incorrect candidate")
                info["manifest_sha256"] = sha(path.parent/"manifest.json")
            previous = [r for r in result["episodes"] if r["actor"] == name]
            if previous:
                require(info == result["models"][name], "Changed evaluated model")
                check(folder/name/"meta.txt", prior.CONTROL_SHA)
                for r in previous:
                    for k, key in (("csv", "csv_sha256"), ("servo_file", "servo_sha256"), ("trace", "trace_sha256")):
                        if k in r:
                            check(folder/r[k], r[key])
                if not verify:
                    continue
            temp = cache/name
            temp.mkdir()
            meta = temp/"meta.txt"
            meta.write_bytes(metadata)
            check(meta, prior.CONTROL_SHA)

            def trial(c):
                log = temp/(c["case"]+".csv")
                active = temp/(c["case"]+".servo.json")
                trace = temp/(c["case"]+".bin")
                capture = name.startswith("relay_")
                case = dict(c, flags=[*c["flags"], "--trace", str(trace)]) if capture else c
                stdout = prior.stride.old.simulate(build, cache, model, meta, case, log, active)
                row = prior.lead.measure(name, dict(c, split="holdout"), log, active, scenes, {}, stdout, verify)
                row["split"] = c["split"]
                if (name, c["case"]) in refs:
                    ref = refs[name, c["case"]]
                    require(row == dict(ref, split="regression"), "Regression did not reproduce")
                if capture:
                    row.update(trace=name+"/"+trace.name, trace_sha256=sha(trace))
                return row

            rows = list(pool.map(trial, cases))
            if verify:
                require(rows == previous, f"Nonrepeatable native record for {name}")
            else:
                require(not (folder/name).exists(), "Unexpected destination")
                with tempfile.TemporaryDirectory(dir=folder) as stage:
                    (Path(stage)/name).mkdir()
                    for f in temp.iterdir():
                        dest = Path(stage)/name/f.name
                        shutil.copyfile(f, dest)
                        check(dest, sha(f))
                    (Path(stage)/name).rename(folder/name)
                result["models"][name] = info
                result["episodes"].extend(rows)
                result["complete"] = set(result["models"]) == set(NAMES)
                write_json(summary, result)
            print(name, len(rows), "verified" if verify else "saved", flush=True)
        check(folder/"matrix.json", digest)
        if verify:
            check(summary, saved)
            audit = dict(episodes=len(result["episodes"]), ticks=sum(r["ticks"] for r in result["episodes"]),
                         summary_sha256=saved, matrix_sha256=digest, native_regenerated=True,
                         regression_matches=sum((r["actor"], r["case"]) in refs for r in result["episodes"]))
            write_json(root/"audit.json", audit)
            print(json.dumps(audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--build-dir", type=Path, default=BUILD)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    p.add_argument("--arms", choices=ROLES, nargs="+", default=ROLES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.root, a.build_dir, {arm+"_"+s for arm in a.arms for s in SEEDS}, a.jobs, a.verify)
