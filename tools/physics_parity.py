"""Offline CPU-only G1 audit. Compare actual mjlab tasks to a C++ SIL recording."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not a.size or a.shape != b.shape or not np.isfinite(a - b).all():
        raise ValueError("Missing, incompatible or nonfinite measurements")
    d = np.abs(a - b)
    return dict(max=float(d.max()), rms=float(np.sqrt((d * d).mean())))


def check(label, metric, limit):
    if not np.isfinite(metric["max"]) or metric["max"] > limit:
        raise RuntimeError(f"{label} exceeds {limit}: {metric}")


def verify_trial(mode, trial):
    """Fixture-specific software regression bounds. These are not safety limits."""
    if trial["actor_corruption"] or any(any(lags) for lags in trial["actuator_delay_ticks"]):
        raise RuntimeError("unexpected noise or extra actuator delay")
    if not mode:
        return
    if trial["physics"]["training"] != trial["physics"]["deployment"]:
        raise RuntimeError("transport trial solver configuration mismatch")
    for terrain, bound in (("contact", 0.01), ("air", 1.0e-4)):
        data = trial["steps"][terrain]
        check(f"{mode} {terrain} initial torque", data["first_torque_nm"], 1.0e-4)
        for t in ("t2_ms", "t20_ms"):
            check(f"{mode} {terrain} {t} velocity", data[t]["dq_rad_s"], bound)
    if mode == "tick":
        rays = trial["rays"]
        if not rays["missing"] or rays["shared_rays"] < 1000:
            raise RuntimeError("insufficient scan coverage")
        for field in ("shared_first_m", "stairs_m", "gaps_m"):
            check(field, rays[field], 1.0e-5)


def actuator_order(ids, n=29):
    """Map controller joint order to MuJoCo actuator IDs. Joint 0 is the free base."""
    ids = np.asarray(ids)
    if not np.array_equal(np.sort(ids), np.arange(1, n + 1)):
        raise ValueError("Expected exactly one actuator per hinge")
    return np.argsort(ids)


def meta_arrays(path):
    rows = dict(line.split("=", 1) for line in path.read_text().splitlines())
    names = rows.pop("joint_names").split(",")
    params = {
        k: np.asarray(rows[k].split(","), dtype=np.float32)
        for k in ("joint_stiffness", "joint_damping", "action_scale", "default_joint_pos")
    }
    if (
        len(set(names)) != 29
        or len(names) != 29
        or any(a.shape != (29,) or not np.isfinite(a).all() for a in params.values())
    ):
        raise ValueError("Invalid G1 metadata")
    return names, params


def targets(p, actions):
    return p["default_joint_pos"] + p["action_scale"] * actions


def record(build, source, out):
    from cpp_deploy.run_sil import TRACE

    root = source / "test"
    summary = json.loads((root / "summary.json").read_bytes())
    actor = summary["models"]["initial"]
    matrix = root / "matrix.json"
    scene = root / "h8_x88_w33.mjb"
    model = source / "models/initial/perceptive.onnx"
    meta = root / "initial/meta.txt"
    exe = build / "g1_cpp_sim"
    files = (
        (matrix, summary["matrix_sha256"]),
        (model, actor["sha256"]),
        (meta, actor["meta_sha256"]),
        (scene, json.loads(matrix.read_bytes())["scenes"][scene.stem]["sha256"]),
    )
    for path, expected in files:
        if sha(path) != expected:
            raise ValueError(f"Unexpected artifact {path}")
    out.mkdir(parents=True, exist_ok=False)
    pose, trace = out / "pose.bin", out / "trace.bin"
    cmd = list(
        map(
            str,
            [
                exe,
                scene,
                model,
                meta,
                1.0,
                0.63,
                0,
                0,
                0.73,
                out / "test.csv",
                "--imu-heading",
                "--pose-log",
                pose,
                "--trace",
                trace,
            ],
        )
    )
    subprocess.run(cmd, check=True)
    log = np.fromfile(trace, dtype=TRACE)
    x = np.fromfile(pose, dtype="<f8").reshape((-1, 37))
    if (
        log.size != 500
        or x.shape != (501, 37)
        or not np.array_equal(log["now_us"], np.arange(500) * 2000)
        or not np.array_equal(log["scan_timestamp_us"][::10], log["now_us"][::10])
        or np.max(np.abs(x[:, 0] - np.arange(501) * 0.002)) > 1e-10
    ):
        raise ValueError("C++ sample clock or episode length changed")
    names, p = meta_arrays(meta)
    q_err = error(targets(p, log["raw_action"]), log["q_des"])
    check("raw_action -> q_des", q_err, 1e-6)
    info = dict(
        cli=cmd,
        q_des_rad=q_err,
        hashes={
            str(f): sha(f)
            for f in (*(path for path, _ in files), exe, build / "libg1_controller.so", trace, pose)
        },
    )
    return info, scene, log, x[:, 1:], names, p


def physics(m, b, names, p):
    """Check nominal model and gain attributes before any randomization."""
    import mujoco as mj

    def settings(model):
        opt = model.opt
        return dict(
            integrator=mj.mjtIntegrator(opt.integrator).name,
            solver=mj.mjtSolver(opt.solver).name,
            dt=opt.timestep,
            iterations=opt.iterations,
            ls_iterations=opt.ls_iterations,
            tolerance=opt.tolerance,
            ls_tolerance=opt.ls_tolerance,
            cone=mj.mjtCone(opt.cone).name,
            disableflags=opt.disableflags,
        )

    for model in m, b:
        if [model.joint(i).name for i in range(1, model.njnt)] != ["robot/" + s for s in names]:
            raise ValueError("G1 action and joint orders differ")
        if model.actuator_ctrllimited.any() or not model.actuator_forcelimited.all():
            raise ValueError("Unexpected clamp semantics")
    ix = actuator_order(m.actuator_trnid[:, 0])
    fields = (
        "body_mass body_ipos body_inertia body_iquat body_pos body_quat jnt_range jnt_axis "
        "dof_armature dof_frictionloss dof_damping actuator_trnid actuator_gainprm "
        "actuator_biasprm actuator_forcerange actuator_gear"
    ).split()
    attrs = {k: error(getattr(m, k), getattr(b, k))["max"] for k in fields}
    for k in (
        "geom_bodyid geom_size geom_pos geom_quat geom_type geom_solref geom_solimp "
        "geom_friction geom_condim geom_contype geom_conaffinity"
    ).split():
        attrs[k] = error(getattr(m, k)[m.geom_group != 0], getattr(b, k)[b.geom_group != 0])["max"]
    if max(attrs.values()) > 1e-8:
        raise RuntimeError(f"Nominal plant differs: {attrs}")
    kp = error(p["joint_stiffness"], m.actuator_gainprm[ix, 0])
    kd = error(p["joint_damping"], -m.actuator_biasprm[ix, 2])
    check("kp", kp, 1e-5)
    check("kd", kd, 1e-5)
    return dict(
        training=settings(m),
        deployment=settings(b),
        max_abs=attrs,
        kp=kp["max"],
        kd=kd["max"],
        mass_kg=float(m.body_mass.sum()),
        reordered_actuators=int((ix != np.arange(29)).sum()),
    )


def reference(b, p, pose, action, ticks, *, native=False, implicit=False):
    """C MuJoCo on the deployment MJB. Only the in-memory clone is changed."""
    import mujoco as mj

    model = copy.copy(b)
    ix = actuator_order(model.actuator_trnid[:, 0])
    if implicit:
        model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if not native:
        model.actuator_gainprm[:, 0] = 1.0
        model.actuator_biasprm[:, 1:3] = 0.0
        model.actuator_ctrllimited[:] = 0
    limit = model.actuator_forcerange[ix, 1].astype(np.float32)
    qs, vs, contacts, torque = [], [], [], []
    for i, k in enumerate(ticks):
        d = mj.MjData(model)
        d.qpos[:] = pose[k]
        if k:
            mj.mj_differentiatePos(model, d.qvel, 0.002, pose[k - 1], pose[k])
        if i >= len(ticks) // 2:
            d.qpos[2] += 0.35
        q, v, c, tau = [d.qpos.copy()], [d.qvel.copy()], [], []
        mj.mj_forward(model, d)
        for _ in range(10):
            if native:
                d.ctrl[ix] = action[k]
            else:
                effort = (
                    p["joint_stiffness"] * (action[k] - d.qpos[7:]) - p["joint_damping"] * d.qvel[6:]
                )
                d.ctrl[ix] = np.clip(effort, -limit, limit)
            mj.mj_step(model, d)
            c.append(d.ncon)
            q.append(d.qpos.copy())
            v.append(d.qvel.copy())
            tau.append(d.actuator_force[ix].copy())
            mj.mj_forward(model, d)
        qs.append(q)
        vs.append(v)
        contacts.append(c)
        torque.append(tau)
    return tuple(map(np.asarray, (qs, vs, contacts, torque)))


def metrics(q, v, tau, ref):
    n = len(q) // 2
    result = {}
    for name, rows in (("contact", slice(None, n)), ("air", slice(n, None))):
        result[name] = dict(n=n, first_torque_nm=error(tau[rows, 0], ref[3][rows, 0]))
        for t in (1, 10):
            result[name][f"t{2 * t}_ms"] = dict(
                q_rad=error(q[rows, t, 7:], ref[0][rows, t, 7:]),
                dq_rad_s=error(v[rows, t, 6:], ref[1][rows, t, 6:]),
            )
    return result


def warp_trial(mode, b, p, names, ref, actions, out, pose, log):
    import torch
    import mujoco_warp as mw
    from perceptive_wbc import create_perceptive_terrain_env

    n = len(actions)
    env = create_perceptive_terrain_env(
        "", n, "cpu", foot_contacts=True, seed=5837, strict_solver=True, straight=True, transport=mode
    )
    obs, _ = env.reset()
    sim = env.sim
    m = sim.mj_model
    robot = env.scene["robot"]
    link = env.action_manager.get_term("joint_pos")
    ix = actuator_order(m.actuator_trnid[:, 0])
    info = physics(m, b, names, p)
    bias = robot.data.encoder_bias
    results = dict(
        physics=info,
        actor_corruption=env.cfg.observations["actor"].enable_corruption,
        actuator_delay_ticks=[[a.cfg.delay_min_lag, a.cfg.delay_max_lag] for a in robot.actuators],
        scale=error(link._scale[0], p["action_scale"]),
        offset=error(robot.data.default_joint_pos[0], p["default_joint_pos"]),
        startup=dict(
            encoder_bias_rad=float(bias.abs().max()),
            com_offset_m=float(np.max(np.abs(sim.model.body_ipos.numpy() - m.body_ipos))),
            friction_change=float(np.max(np.abs(sim.model.geom_friction.numpy() - m.geom_friction))),
            actor_q=error(
                obs["actor"][:, 6:35], robot.data.joint_pos - robot.data.default_joint_pos + bias
            ),
        ),
    )
    check("actor angle + bias", results["startup"]["actor_q"], 1e-6)
    check("scale", results["scale"], 1e-7)
    check("offset", results["offset"], 1e-7)
    if mode:
        link.arrival.zero_()
        link.sensor.zero_()
    # At zero transport delay, trace the motor target through the real action term.
    raw = torch.as_tensor(actions.copy())
    env.action_manager.process_action(raw)
    env.action_manager.apply_action()
    env.scene.write_data_to_sim()
    expected = targets(p, actions)
    results["startup"]["target_before_compensation_rad"] = error(sim.data.ctrl[:, ix], expected)
    results["startup"]["target_plus_bias_rad"] = error(sim.data.ctrl[:, ix] + bias, expected)
    check("servo offset", results["startup"]["target_plus_bias_rad"], 1e-6)
    if mode:
        for _ in range(9):
            env.action_manager.apply_action()

    # Remove only the three measured startup perturbations in this disposable CPU instance.
    sim.model.body_ipos[:] = torch.as_tensor(m.body_ipos)
    sim.model.geom_friction[:] = torch.as_tensor(m.geom_friction)
    bias.zero_()
    sim.recompute_constants(mw.SetConstGroup.ALL)
    env.reset()
    if mode:
        link.arrival.zero_()
        link.sensor.zero_()
    # Use measured poses on the flat approach, translated to the flat training tile.
    origin = env.scene.terrain.terrain_origins[0, 0]
    sim.data.qpos[:] = torch.as_tensor(ref[0][:, 0])
    sim.data.qpos[:, :3] += origin
    sim.data.qvel[:] = torch.as_tensor(ref[1][:, 0])
    sim.data.qacc_warmstart.zero_()
    sim.forward()
    env.action_manager.process_action(raw)
    q = [sim.data.qpos.clone()]
    v = [sim.data.qvel.clone()]
    tau = []
    for _ in range(10):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        sim.step()
        tau.append(sim.data.actuator_force[:, ix].clone())
        q.append(sim.data.qpos.clone())
        v.append(sim.data.qvel.clone())
        env.scene.update(dt=0.002)
    results["target_nominal_rad"] = error(sim.data.ctrl[:, ix], expected)
    check("nominal command", results["target_nominal_rad"], 1e-6)
    q, v, tau = [torch.stack(z, dim=1).numpy() for z in (q, v, tau)]
    results["steps"] = metrics(q, v, tau, ref)
    np.savez_compressed(out / f"warp_{mode or 'original'}.npz", q=q, v=v, torque=tau)
    if mode == "tick":
        results["rays"] = scan_probes(env, out, pose, log)
    env.close()
    verify_trial(mode, results)
    return results


def scan_probes(env, out, pose, log):
    import torch
    import mujoco as mj
    from perceptive_wbc import distances_to_height_scan
    from mujoco_deploy_utils import compute_mujoco_height_scan

    m = env.sim.mj_model
    d = mj.MjData(m)
    pelvis = m.body("robot/pelvis").id
    x = env.sim.data.qpos[:]
    if x.shape != (24, 36):
        raise ValueError("Expected 24 G1 probes")
    for i in range(x.shape[0]):
        # 8 cm stairs and gaps, two rows each. Yaw and tilt vary together.
        origin = env.scene.terrain.terrain_origins[(i // 6) % 2, 3 + i // 12]
        x[i, :3] = origin + torch.tensor([0.05 + 0.262 * (i % 6), 0.03, 0.96])
        quat = np.zeros(4)
        mj.mju_euler2Quat(quat, np.array([0.07, -0.11, -0.39 + 0.146 * (i % 6)]), "xyz")
        x[i, 3:7] = torch.as_tensor(quat)
    env.sim.forward()
    env.sim.sense()
    actual = distances_to_height_scan(env.scene["height_scan"].data.distances).numpy()
    expected = []
    for probe in x.numpy():
        d.qpos[:] = probe
        mj.mj_forward(m, d)
        expected.append(compute_mujoco_height_scan(m, d, pelvis))
    expected = np.stack(expected)
    # Compare real C++ samples with the training sensor after aligning the first riser.
    # The second riser differs (0.30 vs 0.33 m), so mask by geometry, never by error.
    probes = x.numpy().copy()
    actual = actual.copy()
    recorded = pose[:240:10]
    x[:] = torch.as_tensor(recorded)
    x[:, :3] += env.scene.terrain.terrain_origins[0, 3]
    x[:, 0] += 0.12
    env.sim.forward()
    env.sim.sense()
    first = distances_to_height_scan(env.scene["height_scan"].data.distances).numpy()
    mask = first_riser_mask(recorded)
    target = log["scan"][:240:10]
    np.savez_compressed(
        out / "training_rays.npz",
        qpos=probes,
        actual=actual,
        expected=expected,
        aligned=first,
        cpp=target,
        eligible=mask,
    )
    return dict(
        rays=actual.size,
        missing=int(np.sum(expected == np.float32(-0.60))),
        shared_rays=int(mask.sum()),
        shared_first_m=error(first[mask], target[mask]),
        stairs_m=error(actual[:12], expected[:12]),
        gaps_m=error(actual[12:], expected[12:]),
    )


def first_riser_mask(poses):
    w, x, y, z = poses[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    grid_x, grid_y = np.meshgrid(np.linspace(-0.30, 1.10, 9), np.linspace(-0.45, 0.45, 7))
    world_x = (
        poses[:, 0, None] + np.cos(yaw[:, None]) * grid_x.ravel() - np.sin(yaw[:, None]) * grid_y.ravel()
    )
    return world_x < 0.88 + 0.30


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import mujoco as mj
    import torch
    from mujoco_deploy_utils import compute_mujoco_height_scan

    torch.set_num_threads(1)
    out = args.output
    info, scene, log, pose, names, p = record(args.build, args.source, out)
    b = mj.MjModel.from_binary_path(str(scene))
    d = mj.MjData(b)
    expected = []
    for current in pose[:-1:10]:
        d.qpos[:] = current
        mj.mj_forward(b, d)
        expected.append(compute_mujoco_height_scan(b, d, b.body("robot/pelvis").id))
    info.update(scan_rays=log["scan"][::10].size, scan_m=error(log["scan"][::10], expected))
    check("C++ rays", info["scan_m"], 1e-5)
    sampled = np.arange(20, 241, 20)
    ticks = np.tile(sampled, 2)
    ref = reference(b, p, pose, log["q_des"], ticks)
    if not (ref[2][:12] > 0).all() or ref[2][12:].any():
        raise ValueError("Contact and airborne cases have changed")
    info.update(
        q_replay_rad=error(ref[0][:12, -1, 7:], pose[sampled + 10, 7:]),
        dq_replay_rad_s=error(ref[1][:12, -1, 6:], log["dq"][sampled + 10]),
        ticks=sampled.tolist(),
        contact_count=ref[2][:12, 0].tolist(),
    )
    check("reference velocity", info["dq_replay_rad_s"], 1e-4)
    np.savez_compressed(out / "reference.npz", q=ref[0], v=ref[1], contacts=ref[2], torque=ref[3])
    import mjlab
    import warp
    from importlib.metadata import version

    root = Path(mjlab.__file__).parent
    result = dict(
        cpp=info,
        mujoco=mj.__version__,
        mujoco_warp=version("mujoco-warp"),
        warp=warp.__version__,
        torch=torch.__version__,
        mjlab_hashes={
            s: sha(root / s)
            for s in (
                "sim/sim.py",
                "envs/mdp/actions/actions.py",
                "sensor/raycast_sensor.py",
                "asset_zoo/robots/unitree_g1/g1_constants.py",
            )
        },
        source_hashes={
            str(k): sha(k)
            for k in (
                Path(__file__).relative_to(Path.cwd()),
                "perceptive_wbc.py",
                "deployment_timing.py",
                "ascent_training.py",
                "mujoco_deploy_utils.py",
            )
        },
    )
    for key, flags in (
        ("position_euler", dict(native=True)),
        ("position_implicitfast", dict(native=True, implicit=True)),
        ("torque_implicitfast", dict(implicit=True)),
    ):
        q, v, _, tau = reference(b, p, pose, log["q_des"], ticks, **flags)
        result[key] = metrics(q, v, tau, ref)
    for mode in (None, "tick", "step"):
        result[mode or "original"] = warp_trial(
            mode, b, p, names, ref, log["raw_action"][ticks], out, pose, log
        )
        print(mode or "original", result[mode or "original"]["steps"], flush=True)
    result["artifacts"] = {f.name: sha(f) for f in sorted(out.glob("*.npz"))}
    result["regression_checks_passed"] = True
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("runs/g1_ascent"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
