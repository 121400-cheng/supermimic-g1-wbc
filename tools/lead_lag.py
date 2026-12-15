"""One-factor actuator sensitivity on the five held-out G1 Lead gap courses.

Run python -m tools.lead_lag --jobs 2. Both native passes use the original
scenes, commands, model files and random seeds. --verify only reads saved data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from tools import eval_lead as lead, eval_stride as stride, replay_waits
from tools.eval_ascent import check, dump, run_sil, score
from tools.foothold_phase import read_csv
from tools.servo_stress import check_servo, require
from tools.stairs import sha

SOURCE = Path("runs/g1_lead/eval")
SUMMARY = "5213300a9a977ffda2436481075e44451614cae3a0f0186960dcaf2fd8105f32"
MATRIX = "255a78f5b4581a94fc83b6f6f19f432d7807ff51c27922bd73e656b347d298b9"
ROLES = ("fusion", "plan", "servo", "lead")
SEEDS = ("s1", "s2")
ACTORS = tuple(f"{role}_{seed}" for role in ROLES for seed in SEEDS)
# Electrical response time constant and command FIFO delay, in milliseconds.
SETTINGS = {"combined": (4, 8), "motor8": (8, 8), "actuator16": (4, 16)}
METRICS = ("passed", "clean_pass", "fall", "stop", "wall", "pit")


def bases():
    cases = [c for c in lead.matrix() if c["scene"] == "gap" and c["profile"] == "combined"
             and c["split"] == "holdout" and not c.get("stress")]
    require(len(cases) == len({c["course"] for c in cases}) == 5, "Incomplete reference panel")
    return cases


def variant(case, setting):
    """Replace a single value in the original, immutable CLI argument vector."""
    ref = next((c for c in bases() if c["case"] == case["case"]), None)
    require(ref == case and setting in SETTINGS, "Unexpected reference case or setting")
    flags = case["flags"].copy()
    for key, baseline, value in zip(("--motor-tau-ms", "--actuator-ms"),
                                    SETTINGS["combined"], SETTINGS[setting], strict=True):
        require(flags.count(key) == 1 and flags[flags.index(key) + 1] == str(baseline), f"Invalid {key}")
        flags[flags.index(key) + 1] = str(value)
    require(sum(a != b for a, b in zip(flags, case["flags"], strict=True)) == int(setting != "combined"),
            "Unexpected changes to control arguments")
    return dict(case, flags=flags)


def clocks(d, setting):
    """The normal combined evaluator assumes equal sensor and actuator FIFOs."""
    tau, delay = SETTINGS[setting]
    profile = run_sil.Profile(sensor_ms=8, actuator_ms=delay, motor_tau_ms=tau)
    n = len(d)
    expected = replay_waits.timeline(n, profile, np.zeros((n + 9) // 10, dtype=int))
    require(np.allclose(d["t"], (np.arange(n) + 1) / 500, atol=1e-8, rtol=0), "Broken physics clock")
    flags = ("stop", "survived", "fail_drop", "fail_tilt", "fail_height")
    require(all(np.isin(d[k], (0, 1)).all() for k in flags), "Invalid termination flag")
    failed = np.logical_or.reduce([d[k] for k in flags[2:]])
    valid = d["stop"] == 0
    require(np.array_equal(failed, d["survived"] == 0) and not (failed | ~valid)[:-1].any(),
            "Inconsistent survival status")
    require(not any(d[k].any() for k in ("dropped", "rejected", "rx_fault", "late_us")),
            "Unexpected transport or clock fault")
    for key, ticks in expected.items():
        require(np.array_equal(d[key][valid], ticks[valid]), f"Unexpected {key}")
    ages = d["applied_age_us"][valid & (d["applied_seq"] > 0)] / 1000
    first = np.flatnonzero(d["applied_seq"] > 0)
    return dict(ticks=n, drop=bool(d["fail_drop"].any()),
                timing=dict(first_effect_tick=int(first[0]) if len(first) else None,
                            applied_ms=dict(p95=float(np.percentile(ages, 95)), max=float(ages.max()))
                            if len(ages) else None))


def measure(actor, case, setting, csv, servo, gaps, stdout, protocol):
    spec = variant(case, setting)
    raw = score(csv, spec, gaps)
    timing = clocks(read_csv(csv), setting)
    stats = json.loads(servo.read_bytes())
    check_servo(stats, "combined", timing["ticks"], raw["stop"])
    ticks = timing["ticks"]
    require(stdout == f"MuJoCo {protocol['mujoco']}, ORT {protocol['ort']}, dim=999, "
            f"policy_ticks={(ticks + 9) // 10}, sim_s={ticks / 500:g}, link=none", "Unexpected native output")
    result = stride.command_score({**spec, **raw, **timing, "actor": actor, "servo": stats,
                                   "cpp": stdout, "csv": f"{actor}/{csv.name}", "csv_sha256": sha(csv),
                                   "servo_file": f"{actor}/{servo.name}", "servo_sha256": sha(servo)})
    stride.verify_command(csv, result, gaps)
    return result


def paired(new, old):
    require(new.keys() == old.keys() and len(new) == 10, "Unmatched seed or course")
    report = {}
    for key in ("passed", "clean_pass", "fall"):
        gains = [k for k in new if new[k][key] and not old[k][key]]
        losses = [k for k in new if not new[k][key] and old[k][key]]
        report[key] = dict(gained=len(gains), lost=len(losses), gained_cases=gains, lost_cases=losses)
    return report


def aggregate(rows):
    keys = [(s, a, c["case"]) for s in SETTINGS for a in ACTORS for c in bases()]
    require([(r["setting"], r["actor"], r["case"]) for r in rows] == keys, "Missing or repeated trial")
    index = dict(zip(keys, rows, strict=True))
    for r in rows:
        for key in METRICS:
            require(isinstance(r[key], bool), f"Invalid flag: {key}")
        require(r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"])), "Invalid clean pass")
    stats, comparisons, changes = {}, {}, {}
    for setting in SETTINGS:
        arms = {role: {f"{seed}/{c['case']}": index[setting, f"{role}_{seed}", c["case"]]
                       for seed in SEEDS for c in bases()} for role in ROLES}
        stats[setting] = {role: dict(count=len(group),
                                     **{key: sum(r[key] for r in group.values()) for key in METRICS})
                          for role, group in arms.items()}
        comparisons[setting] = {f"{a}_vs_{b}": paired(arms[a], arms[b]) for a, b in (
            ("lead", "plan"), ("servo", "fusion"), ("lead", "fusion"))}
        if setting == "combined":
            reference = arms
        else:
            changes[setting] = {role: paired(arms[role], reference[role]) for role in ROLES}
    return dict(stats=stats, paired=comparisons, vs_combined=changes)


def source(build):
    check(SOURCE / "summary.json", SUMMARY)
    check(SOURCE / "matrix.json", MATRIX)
    report = json.loads((SOURCE / "summary.json").read_bytes())
    doc = lead.freeze(SOURCE, build, lead.sources()[0], verify=True)
    require(report["complete"] and report["matrix_sha256"] == MATRIX
            and set(report["models"]) == lead.ACTORS, "Incomplete 400-trial source")
    stride.old.audit.check_order(report["episodes"], lead.ACTORS, doc["protocol"]["cases"])
    models = {}
    for name in ACTORS:
        item = report["models"][name]
        path, meta = SOURCE / item["relative_path"], SOURCE / name / "meta.txt"
        check(path, item["sha256"])
        check(meta, lead.CONTROL_SHA)
        require(item["meta_sha256"] == lead.CONTROL_SHA and lead.metadata(path, name) == meta.read_bytes(),
                "Changed control metadata")
        models[name] = path, meta
    return doc, models, {(r["actor"], r["case"]): r for r in report["episodes"]}


def run(build, root, review, jobs, verify=False):
    require(1 <= jobs <= 2, "Use one or two workers")
    doc, models, original = source(build)
    protocol = dict(matrix_sha256=MATRIX, summary_sha256=SUMMARY, script_sha256=sha(Path(__file__)),
                    sensor_ms=8, settings={s: dict(motor_tau_ms=tau, actuator_ms=lag)
                                           for s, (tau, lag) in SETTINGS.items()})
    dest = root / "summary.json"
    saved = None
    if verify:
        saved = json.loads(dest.read_bytes())
        require(saved["protocol"] == protocol and len(saved["episodes"]) == 120, "Changed run protocol")
    else:
        require(not dest.exists() and not review.exists(), "Existing report, use --verify")
        root.mkdir(parents=True, exist_ok=True)

    def trial(item):
        i, (setting, actor, case) = item
        name, spec = case["case"], variant(case, setting)
        model, meta = models[actor]
        ref = original[actor, name]
        gaps = doc["scenes"][case["course"]]["gaps_m"]
        folder = (SOURCE if setting == "combined" else root / setting) / actor
        csv, servo = folder / (name + ".csv"), folder / (name + ".servo.json")
        if setting == "combined":
            stdout = ref["cpp"]
        elif verify:
            stdout = saved["episodes"][i]["cpp"]
        else:
            folder.mkdir(parents=True, exist_ok=True)
            stdout = stride.old.simulate(build, SOURCE, model, meta, spec, csv, servo)
        row = measure(actor, case, setting, csv, servo, gaps, stdout, doc["protocol"])
        if setting == "combined":
            require(row == ref, f"Main score or file mismatch: {csv}")
        else:
            require(row["csv_sha256"] != ref["csv_sha256"], f"No change in actuator response: {csv}")
            if not verify:
                with tempfile.TemporaryDirectory() as tmp:
                    alt, stats = Path(tmp) / csv.name, Path(tmp) / servo.name
                    second = stride.old.simulate(build, SOURCE, model, meta, spec, alt, stats)
                    check(alt, row["csv_sha256"])
                    check(stats, row["servo_sha256"])
                    require(second == stdout, f"Native regeneration changed: {csv}")
        record = dict(row, setting=setting, regenerated=setting != "combined")
        if verify:
            require(record == saved["episodes"][i], f"Saved run mismatch: {csv}")
        return record

    records = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for setting in SETTINGS:
            items = [(setting, actor, c) for actor in ACTORS for c in bases()]
            records.extend(pool.map(trial, enumerate(items, start=len(records))))
            print(setting, "checked", len(items), flush=True)
    check(SOURCE / "summary.json", SUMMARY)
    check(SOURCE / "matrix.json", MATRIX)
    report = dict(protocol=protocol, episodes=records, **aggregate(records))
    if verify:
        require(report == saved, "Recomputed summary differs")
    else:
        dump(dest, report)
    results = dict(protocol=protocol, native_regenerated=80, reference_checked=40,
                   ticks=sum(r["ticks"] for r in records), lag_sha256=sha(dest),
                   **{k: report[k] for k in ("stats", "paired", "vs_combined")})
    if verify:
        require(results == json.loads(review.read_bytes()), "Review differs from per-episode evidence")
    else:
        review.parent.mkdir(parents=True, exist_ok=True)
        dump(review, results)
    print(json.dumps(results["stats"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_lead/lag"))
    parser.add_argument("--review", type=Path, default=Path("review/g1-lead/lag.json"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.build_dir, args.root, args.review, args.jobs, args.verify)
