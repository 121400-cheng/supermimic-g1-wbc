"""Out-of-sample test of the old swing kernels on real commands from simulated Horizon rollouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import eval_horizon as ev, fusion_pulse
from tools.foothold_phase import read_csv
from tools.lead_pulse import check_intervention
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json

ARMS = ("mpc", "horizon")
FEET = ("left", "right")
AXES = ("ankle_x", "sole_z")
TIMES = np.arange(20, 161, 20)
MIN_RAD = .010
WINDOW = 80  # 160 ms at 500 Hz
PITCH = np.array([[0, 3, 4], [6, 9, 10]])


def doses(actual, base, scale):
    """Recover deployed lift/reach from the action difference on identical packet histories."""
    delta = (actual-base)*scale
    hip, lift, ankle = delta[:, PITCH].transpose(2, 0, 1)
    reach = .5*(ankle-hip)
    expected = np.zeros_like(delta)
    expected[:, PITCH] = np.stack((-.5*lift-reach, lift, -.5*lift+reach), axis=-1)
    require(np.max(abs(delta-expected)) < 1.e-6 and abs(lift).max() <= .125001
            and abs(reach).max() <= .070001, "Action is not a bounded pair of pitch corrections")
    return np.stack((lift, reach), axis=-1)


def select(data, commands):
    """First eligible decision. Never condition on future contacts or response magnitude."""
    require(commands.shape == ((len(data)+9)//10, 2, 2) and np.isfinite(commands).all(), "Wrong commands")
    collisions = np.logical_or.reduce([data[foot+k] > 0 for foot in FEET for k in ("_wall", "_pit")])
    hit = collisions.cumsum()
    for tick in range(10, len(data)-WINDOW+1, 10):
        if hit[tick-1]:
            break
        magnitude = np.abs(commands[tick//10]).max(axis=-1)
        eligible = [j for j, foot in enumerate(FEET)
                    if data[foot+"_support_fz"][tick-1] < 20 and float(magnitude[j]) >= MIN_RAD]
        if eligible:
            return tick, max(eligible, key=lambda j: magnitude[j])
    return None


def withdraw(action, base, side):
    """Remove both terms by copying just this foot's three Base pitch channels."""
    modified = action.copy()
    modified[PITCH[side]] = base[PITCH[side]]
    return modified


def first_ms(mask):
    indices = np.flatnonzero(mask)
    return int(2*(indices[0]+1)) if len(indices) else None


def response(data, muted, tick, foot, kernel, dose):
    require(tick > 0 and tick % 10 == 0 and len(data) >= tick+WINDOW and len(muted) == tick+WINDOW
            and np.array_equal(data[:tick], muted[:tick]) and data[foot+"_support_fz"][tick-1] < 20,
            "Changed prehistory, loaded leg or censored response")
    points = tick+TIMES//2-1  # CSV observations are end-of-step
    x = np.stack([data[foot+"_"+k][points]-muted[foot+"_"+k][points] for k in AXES], axis=-1)
    pred = sum(float(v)*np.asarray(kernel[k]) for k, v in zip(("lift", "reach"), dose))
    require(pred.shape == x.shape == (8, 2) and np.isfinite([x, pred]).all(), "Invalid response")
    result = dict(predicted_mm=(1000*pred).tolist(), observed_mm=(1000*x).tolist())
    contacts = []
    for variant, trace in (("original", data), ("muted", muted)):
        window = trace[tick:tick+WINDOW]
        load = window[foot+"_support_fz"] >= 20
        impact = (window[foot+"_wall"] > 0) | (window[foot+"_pit"] > 0)
        contacts.append(load | impact)
        result[variant+"_load_ms"] = first_ms(load)
        result[variant+"_impact_ms"] = first_ms(impact)
    result["first_contact_ms"] = first_ms(contacts[0] | contacts[1])
    return result


def score(pred, obs):
    """Rows are episode/time samples, columns ankle X and sole Z. Zero ties have no direction."""
    n = len(obs)
    result = dict(points=n)
    for j, key in enumerate(AXES):
        a, b = pred[:, j], obs[:, j]
        zero, model = (float(np.mean(abs(v))) if n else None for v in (b, a-b))
        valid = (a != 0) & (b != 0)
        same = int(np.count_nonzero((np.sign(a) == np.sign(b)) & valid))
        n_sign = int(valid.sum())
        result[key] = dict(zero_mae_mm=zero, model_mae_mm=model,
                           relative_mae=model/zero if zero else None,
                           signed_points=n_sign, same_direction=same,
                           agreement=same/n_sign if n_sign else None)
    return result


def summarize(rows):
    valid = [r for r in rows if r["eligible"]]
    out = dict(trials=len(rows), eligible=len(valid), uncovered=len(rows)-len(valid))
    pred, obs = (np.asarray([r[k] for r in valid]).reshape(-1, 8, 2)
                 for k in ("predicted_mm", "observed_mm"))
    first = np.array([r["first_contact_ms"] or np.inf for r in valid])
    for duration in (80, 160):
        mask = TIMES <= duration
        a, b = pred[:, mask], obs[:, mask]
        contact = first <= duration
        after = first[:, None] <= TIMES[mask]
        stats = {}
        for key, subset in (("all", np.ones(len(first), bool)), ("contact", contact), ("free", ~contact)):
            stats[key] = dict(windows=int(subset.sum()),
                              **score(a[subset].reshape(-1, 2), b[subset].reshape(-1, 2)))
        # Window membership and sample-level contact are distinct when touchdown is near the end.
        for key, subset in (("before_contact", ~after), ("at_or_after_contact", after)):
            stats[key] = dict(windows=int(subset.any(axis=1).sum()), **score(a[subset], b[subset]))
        out[str(duration)+"ms"] = stats
    return out


def packet(frames, default):
    from fusion_policy import filter_history
    from tools.verify_actor_traces import _history
    dec = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), dec["cmd"], dec["scan"])
    edges = filter_history(obs[:, 934:], obs[:, 930], dec["now_us"], dec["scan_timestamp_us"])
    return np.column_stack((obs, edges))


def probe(root, build, models, kernel, sessions, row):
    from cpp_deploy.run_sil import TRACE
    from tools.check_stride import capture
    from tools.export_fusion import predict

    actor = row["actor"]
    folder = root/"eval"
    model = folder/models[actor]["relative_path"]
    frames, default, scale, source = capture(root, build, models[actor], row)
    check(folder/row["csv"], row["csv_sha256"])
    check(folder/row["servo_file"], row["servo_sha256"])
    data = read_csv(folder/row["csv"])
    obs = packet(frames, default)
    actual = predict(sessions[actor], obs)
    require(len(data) == len(frames) and np.array_equal(actual, frames["raw_action"][::10]),
            "Source telemetry or native actor mismatch")
    base = predict(sessions["base_"+actor[-2:]], obs[:, :997])
    commands = doses(actual, base, scale)
    selected = select(data, commands)
    result = dict(actor=actor, case=row["case"], profile=row["profile"], trace_sha256=source,
                  eligible=selected is not None)
    if selected is None:
        return result
    tick, side = selected
    i = tick//10
    dose = commands[i, side]
    original = actual[i]
    modified = withdraw(original, base[i], side)
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp)/"withdraw.onnx"
        fusion_pulse.ablation(model, original, modified, graph)

        def branch(path):
            path.mkdir()
            trial = dict(row, duration_s=(tick+WINDOW)*.002, flags=[*row["flags"], "--trace", str(path/"trace")])
            stdout = ev.stride.old.simulate(build, folder, graph, folder/actor/"meta.txt",
                                            trial, path/"muted.csv", path/"servo.json")
            return dict(cpp=stdout, csv_sha256=sha(path/"muted.csv"), servo_sha256=sha(path/"servo.json"),
                        trace_sha256=sha(path/"trace"))

        path = Path(tmp)/"first"
        hashes = branch(path)
        require(hashes == branch(Path(tmp)/"repeat"), "Non-repeatable withdrawal")
        muted = read_csv(path/"muted.csv")
        require((path/"trace").stat().st_size == (tick+WINDOW)*TRACE.itemsize, "Truncated branch")
        alt = np.fromfile(path/"trace", dtype=TRACE)
        require(np.array_equal(frames[:tick], alt[:tick]) and
                np.array_equal(alt["now_us"], frames["now_us"][:len(alt)]), "Mismatched branch clocks")
        raw = alt["raw_action"][::10]
        replay = predict(sessions[actor], packet(alt, default))
        check_intervention(original, modified, replay, raw, i)
        diff = frames["q_des"][tick:tick+10]-alt["q_des"][tick:tick+10]
        require(abs(diff-(original-modified)*scale).max() < 1.e-6, "Unexpected deployed intervention")
        return dict(result, tick=tick, foot=FEET[side], lift_rad=float(dose[0]), reach_rad=float(dose[1]),
                    branch=hashes, test_graph_sha256=sha(graph),
                    **response(data, muted, tick, FEET[side], kernel, dose))


def panel(rows):
    cases = {c["case"]: c for c in ev.matrix() if c["split"] == "holdout" and c["scene"] == "gap"
             and not c.get("stress")}
    wanted = {(f"{arm}_s{i}", key) for arm in ARMS for i in (1, 2) for key in cases}
    selected = [r for r in rows if (r["actor"], r["case"]) in wanted]
    require(len(selected) == len(wanted) == 40 and {(r["actor"], r["case"]) for r in selected} == wanted
            and all(all(r[k] == v for k, v in cases[r["case"]].items()) for r in selected),
            "Missing or changed main trial")
    return selected


def run(root, build, review, jobs):
    from tools.export_step import session

    folder = root/"eval"
    source = folder/"summary.json"
    digest = sha(source)
    summary = json.loads(source.read_bytes())
    check(folder/"matrix.json", summary["matrix_sha256"])
    matrix = json.loads((folder/"matrix.json").read_bytes())
    protocol = matrix["protocol"]
    require(summary["complete"] and set(summary["models"]) == ev.ACTORS and len(summary["episodes"]) == 720
            and ev.matrix() == protocol["cases"], "Require the full frozen Horizon panel")
    ev.stride.old.audit.check_order(summary["episodes"], ev.ACTORS, ev.matrix())
    for name in ev.NATIVE:
        check(build/name, protocol["hashes"][name])
    impulse = review/"impulse.json"
    kernel = json.loads(impulse.read_bytes())
    require(kernel["summary_sha256"] == ev.SOURCE_SUMMARY and kernel["output_axes"] == list(AXES)
            and kernel["steps"] == 8 and kernel["step_ms"] == 20, "Unexpected pulse identification")
    check(Path("tools/identify_horizon.py"), kernel["source_sha256"])
    selected = panel(summary["episodes"])
    for course in {r["course"] for r in selected}:
        check(folder/(course+".mjb"), matrix["scenes"][course]["sha256"])
    sessions = {}
    models = summary["models"]
    for actor in sorted({r["actor"] for r in selected} | {"base_s1", "base_s2"}):
        model = folder/models[actor]["relative_path"]
        check(model, models[actor]["sha256"])
        require(models[actor]["meta_sha256"] == ev.CONTROL_SHA, "Different actuator metadata")
        if not actor.startswith("base_"):
            manifest = json.loads((model.parent/"manifest.json").read_bytes())
            check(impulse, manifest["impulse_sha256"])
            require(manifest["sha256"] == models[actor]["sha256"] and
                    manifest["base_sha256"] == models["base_"+actor[-2:]]["sha256"], "Unmatched Base")
        sessions[actor] = session(model)

    def one(row):
        return probe(root, build, models, kernel["kernel"], sessions, row)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        episodes = []
        for item in pool.map(one, selected):
            episodes.append(item)
            if len(episodes) % 10 == 0:
                print("Verified", len(episodes), flush=True)
    check(source, digest)
    groups = {a: [r for r in episodes if r["actor"].startswith(a+"_")] for a in ARMS}
    report = dict(schema=1, summary_sha256=digest, matrix_sha256=summary["matrix_sha256"],
                  impulse_sha256=sha(impulse), source_sha256=sha(Path(__file__)), branch_repeats=2,
                  times_ms=TIMES.tolist(), axes=list(AXES), min_rad=MIN_RAD,
                  method="SIL only. First free foot (<20 N at the last physical tick), no prior wall/pit "
                         "on either leg, full 160 ms available, max(abs(lift), abs(reach)) >= 10 mrad. "
                         "Break ties by larger magnitude, then left foot. One pulse per rollout, "
                         "chosen separately per arm. Remove both terms on that foot for one decision "
                         "and resume the original policy with feedback. Original minus muted, in mm.",
                  prediction="Unchanged old swing kernels times the actual lift/reach issued relative "
                             "to Base on the same history. Zero predicts no effect. relative_mae = model/zero. "
                             "Agreement excludes exact-zero directions. No fitting on these rollouts.",
                  contact="First >=20 N or wall/pit on this foot in either branch. contact/free stratify "
                          "entire windows through each endpoint. before_contact and at_or_after_contact "
                          "stratify individual samples. Repeated samples are not independent trials.",
                  overall=summarize(episodes), by_arm={k: summarize(v) for k, v in groups.items()},
                  by_profile={p: summarize([e for e in episodes if e["profile"] == p])
                              for p in ("clean", "combined")}, episodes=episodes)
    write_json(review/"pulse.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--review", type=Path, default=Path("review/g1-horizon"))
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    print(json.dumps(run(args.root, args.build_dir, args.review, args.jobs)["overall"]["160ms"]["all"]))
