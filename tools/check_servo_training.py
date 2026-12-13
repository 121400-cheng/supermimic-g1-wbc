"""Replay CUDA G1 training inputs through the C++ servo and drive stress headers."""
import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from servo_training import ServoBank

SOURCE = Path("cpp_deploy/tests/servo_replay.cpp")
HEADERS = [Path("cpp_deploy/include") / f"{name}_stress.hpp" for name in ("drive", "servo")]


def parameters(i):
    # Decode independently of servo_training. Last row is the SIL test point.
    if i == 64:
        return 2., .0025, 4.
    return (float(1+2*(i % 2)) if 16 <= i < 24 or i >= 40 else 0.,
            .00125+.0025*((i//2) % 2) if 24 <= i < 32 or i >= 40 else 0.,
            float(2+4*((i//4) % 2)) if i >= 32 else 0.)


def numpy(tensor):
    return tensor.detach().cpu().double().numpy()


def replay(gains, segments):
    stream = StringIO()
    np.savetxt(stream, gains, fmt="%.17g")
    observed = []
    for i, origin, data in segments:
        print(len(data), *parameters(i), file=stream)
        np.savetxt(stream, origin[None], fmt="%.17g")
        np.savetxt(stream, data[..., :3].reshape(-1, 3), fmt="%.17g")
        observed.append(data[..., 3:].reshape(-1, 3))
    with tempfile.TemporaryDirectory() as folder:
        app = Path(folder) / "servo_replay"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Icpp_deploy/include", str(SOURCE),
                        "-o", str(app)], check=True)
        result = subprocess.run([str(app)], text=True, input=stream.getvalue(), capture_output=True, check=True)
        expected = np.fromstring(result.stdout, sep=" ").reshape(-1, 4)
    actual = np.concatenate(observed)
    if len(actual) != len(expected):
        raise RuntimeError("Truncated replay")
    errors = np.abs(actual - expected[:, :3])
    if not (np.isfinite(errors).all() and np.all(errors.max(0) < [1e-6, 1e-4, 1e-6])
            and expected[:, 3].any() and np.any(expected[:, 2])):
        raise RuntimeError(f"Unexpected C++ replay result {errors.max(0)}")
    return dict(joint_ticks=len(actual), saturated=int(expected[:, 3].sum()),
                max_abs_error=dict(zip(("reference_rad", "motor_nm", "passive_nm"), errors.max(0).tolist())))


@torch.no_grad()
def check():
    from perceptive_wbc import create_perceptive_terrain_env

    env = create_perceptive_terrain_env("", 65, "cuda:0", seed=173, foot_contacts=True,
                                        straight=True, strict_solver=True, transport="tick")
    try:
        link = env.action_manager.get_term("joint_pos")
        sim = env.sim
        data = sim.data
        bank = link.servo = ServoBank(sim.mj_model, data, link.offset, "randomized", 173)
        env.reset()
        ids = torch.arange(65, device=link.device)
        subset = ids[::4]
        values = torch.cat((bank.table, bank.table.new_tensor([[4., .002, .0025, -np.expm1(-.5)]])))
        bank.values.copy_(values)
        link.arrival.copy_(ids % 7)
        def origin():
            return link.offset - env.scene["robot"].data.encoder_bias

        starts = [numpy(origin())]
        previous = link.offset.clone()
        records = []
        for k, amp in enumerate((.4, .397, -1., 5., -4., .6)):
            if k == 3:
                ref, tau = bank.reference.clone(), bank.torque.clone()
                env.reset(env_ids=subset)
                starts.append(numpy(origin()))
                ref[subset], tau[subset] = origin()[subset], 0.
                torch.testing.assert_close(bank.reference, ref, rtol=0, atol=0)
                torch.testing.assert_close(bank.torque, tau, rtol=0, atol=0)
                if data.qfrc_applied[subset, 6:].any():
                    raise RuntimeError("Stale load after partial reset")
                previous[subset] = link.offset[subset]
                bank.values[subset] = values[subset]
                link.arrival[subset] = subset % 7
            raw = torch.full_like(link.offset, amp)
            raw[:, ::2] *= -1
            current = raw * link._scale + link.offset
            env.action_manager.process_action(raw)
            for t in range(10):
                target = torch.where(t >= (ids % 7)[:, None], current, previous)
                target = target - env.scene["robot"].data.encoder_bias
                env.action_manager.apply_action()
                env.scene.write_data_to_sim()
                q, v = data.qpos[:, 7:].clone(), data.qvel[:, 6:].clone()
                sim.step()
                records.append(torch.stack((target, q, v, bank.reference, data.actuator_force[:, bank.order],
                                            data.qfrc_applied[:, 6:]), dim=-1))
                env.scene.update(dt=.002)
            previous = current
        samples = numpy(torch.stack(records))
        segments = []
        for i in range(65):
            periods = [(0, 30), (30, 60)] if i % 4 == 0 else [(0, 60)]
            for j, (a, b) in enumerate(periods):
                segments.append((i, starts[j][i], samples[a:b, i]))
        gains = numpy(torch.stack((bank.kp, bank.kd, bank.limit), dim=1))
        return dict(schema=1, physics_hz=500, environments=65, partial_resets=len(subset),
                    delays_ms=list(range(0, 13, 2)), training_codes=64, sil_probe=list(parameters(64)),
                    sources={str(p): sha256(p.read_bytes()).hexdigest() for p in
                             [SOURCE, *HEADERS, Path("servo_training.py"), Path("deployment_timing.py")]},
                    **replay(gains, segments))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("review/g1-adaptation/servo_replay.json"))
    args = parser.parse_args()
    result = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(result)
