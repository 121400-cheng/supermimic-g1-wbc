"""Compare all eight policy heads on Lead histories, then join native outcomes and first CSV changes."""
from __future__ import annotations

import argparse
from copy import copy
import csv
from pathlib import Path

import numpy as np
import torch

from fusion_policy import filter_history
from horizon_policy import FACTORS, PITCH, MAX_SLEW
from tools import eval_horizon as ev
from tools.check_stride import capture
from tools.export_fusion import predict
from tools.export_horizon import ROOT, REVIEW, head, read
from tools.export_step import session
from tools.foothold_phase import read_csv
from tools.servo_stress import require
from tools.step_data import check, pack, sha
from tools.train_step import write_json
from tools.verify_actor_traces import _history

EPS_RAD = 1.e-5
FACTORS_BY_NAME = ("risk", "resid", "mpc")
ARMS = tuple(a for a in FACTORS if a != "lead")
POSITIONS = ("x", "y", "z_pelvis", "left_ankle_x", "right_ankle_x", "left_sole_z", "right_sole_z")


def first(mask):
    found = np.flatnonzero(mask)
    return int(found[0]) if len(found) else None


def without(arm, factor):
    """Remove exactly one active factor while preserving all others."""
    flags = list(FACTORS[arm])
    idx = FACTORS_BY_NAME.index(factor)
    if not flags[idx]:
        return None
    flags[idx] = 0
    return next(k for k, v in FACTORS.items() if v == tuple(flags))


def divergence(a, b, scale):
    """First change on the same history in scaled target radians. No outcome data here."""
    require(a.shape == b.shape == (len(a), 29) and len(a) and scale.shape == (29,)
            and np.all(np.isfinite(scale)) and np.all(scale > 0), "Invalid action layout")
    gap = np.abs((a.astype(np.float64)-b)*scale)
    require(np.isfinite(gap).all(), "Nonfinite target")
    amplitude = gap.max(1)
    return first(amplitude > EPS_RAD), gap


def native_difference(a, b):
    """The command at 2*k ms precedes row k, which is a post-integration sample."""
    n = min(len(a), len(b))
    require(n and a.dtype == b.dtype and all(np.allclose(d["t"], (1+np.arange(len(d)))*.002,
            atol=1.e-8, rtol=0) for d in (a, b)), "Mismatched native telemetry or 500 Hz clock")
    k = first(a[:n] != b[:n])
    peak = np.maximum.reduce([np.abs(a[key][:n]-b[key][:n]) for key in POSITIONS])
    motion = first(peak > .001)
    return dict(common_ticks=n, unequal_lengths=len(a) != len(b),
                csv_start_ms=None if k is None else 2*k, csv_end_ms=None if k is None else 2*(k+1),
                first_fields="" if k is None else "|".join(f for f in a.dtype.names if a[f][k] != b[f][k]),
                position_1mm_ms=None if motion is None else 2*(motion+1))


def mpc_details(cost, feasible, winner, first_bias):
    """Distinguish rejected options, an excluded optimum and a changed first command."""
    best = int(np.argmin(cost))
    require(feasible[0] and feasible[winner] and cost[winner] == cost[feasible].min()
            and np.isfinite(cost).all(), "Inconsistent MPC solution")
    cost_penalty = float(cost[winner]-cost[best])
    difference = float(np.max(np.abs(first_bias[winner]-first_bias[best])))
    return dict(choice=winner, blocked=int((~feasible).sum()), unconstrained_choice=best,
                chosen_cost=float(cost[winner]), zero_cost=float(cost[0]),
                benefit_vs_zero=float(cost[0]-cost[winner]), constraint_cost=cost_penalty,
                optimum_excluded=cost_penalty > 0, constraint_delta_mrad=difference*1000,
                constraint_changed_first=cost_penalty > 0 and difference > EPS_RAD)


def details(model, d, lead, side):
    def value(name, source=d):
        return float(source[name][0, side])

    intent, request = value("intent"), value("request")
    lift, reach = value("nominal_lift"), value("nominal_reach")
    record = dict(radius_mm=1000*value("radius"), support=float(d["support"][0, 0]), weight=value("weight"),
                  lead_lift_mrad=1000*value("lift", lead), lead_reach_mrad=1000*value("reach", lead),
                  intent_mrad=1000*intent, request_mrad=1000*request,
                  lead_assist_mrad=1000*(value("reach", lead)-intent), assist_mrad=1000*(reach-request),
                  arx_forecast_mrad=1000*value("forecast"), residual_mrad=1000*value("residual"),
                  nominal_lift_mrad=1000*lift, nominal_reach_mrad=1000*reach,
                  issued_lift_mrad=1000*value("lift"), issued_reach_mrad=1000*value("reach"))
    if model.use_mpc:
        lift_path = lift*model.mpc.lift_basis[:, 0].numpy()
        reach_path = reach*model.mpc.reach_basis[:, 0].numpy()
        bias = np.stack((-.5*lift_path-reach_path, lift_path, -.5*lift_path+reach_path), axis=-1)
        winner = int(value("choice"))
        require(abs(lift_path[winner]-value("lift")) < 1.e-6 and abs(reach_path[winner]-value("reach")) < 1.e-6,
                "First command inconsistent with predicted sequence")
        record.update(mpc_details(d["cost"][0, side].numpy(), d["feasible"][0, side].numpy(), winner, bias))
        previous = d["previous_step"][0, side].numpy()
        jump = np.abs(previous+np.array([-.5*lift-reach, lift, -.5*lift+reach]))
        record["full_request_exceeds_slew"] = bool((jump > np.maximum(MAX_SLEW, np.abs(previous))).any())
    return record


def load_models(root, review, models, seed):
    sessions, heads = {}, {}
    full, provenance = head(root, review, "horizon", seed)
    for arm in ("base", *FACTORS):
        actor = arm+"_"+seed
        info = models[actor]
        path = root/"eval"/info["relative_path"]
        check(path, info["sha256"])
        check(root/"eval"/actor/"meta.txt", ev.CONTROL_SHA)
        sessions[arm] = session(path)
        if arm == "base":
            require(info["sha256"] == provenance["base_sha256"], "Changed Base")
            continue
        if arm == "lead":
            require(info["sha256"] == provenance["reference_sha256"], "Changed Lead")
        else:
            manifest = read(path.parent/"manifest.json")
            expected = dict(provenance, arm=arm, factors=list(FACTORS[arm]), sha256=info["sha256"])
            require(all(manifest[k] == v for k, v in expected.items()), f"Unmatched {actor} export")
        # Same frozen component weights. Only the three switches differ across variants.
        clone = copy(full)
        clone.use_risk, clone.use_residual, clone.use_mpc = FACTORS[arm]
        heads[arm] = clone
    return sessions, heads


@torch.inference_mode()
def replay(root, build, models, ref, sessions, heads):
    """All command differences are computed before the native comparison is opened."""
    frames, default, scale, digest = capture(root, build, models[ref["actor"]], ref)
    decisions = frames[::10]
    obs = pack(_history(frames, frames["raw_action"], default), decisions["cmd"], decisions["scan"])
    edges = filter_history(obs[:, 934:], obs[:, 930], decisions["now_us"], decisions["scan_timestamp_us"])
    packet = np.column_stack((obs, edges))
    actions = {arm: predict(sessions[arm], packet) for arm in FACTORS}
    require(np.array_equal(actions["lead"], decisions["raw_action"]), "Lead history not reproduced")
    base = predict(sessions["base"], obs)
    results = []
    for arm in ARMS:
        idx, gap = divergence(actions[arm], actions["lead"], scale)
        tiny = first(gap.max(1) > 0.)
        result = dict(arm=arm, trace_sha256=digest, lead_decisions=len(packet),
                      first_nonzero_ms=None if tiny is None else 20*tiny,
                      changed_decisions=int(np.count_nonzero(gap.max(1) > EPS_RAD)),
                      first_ms=None if idx is None else 20*idx)
        for factor in FACTORS_BY_NAME:
            off = without(arm, factor)
            if off is None:
                continue
            when, change = divergence(actions[arm], actions[off], scale)
            result[f"{factor}_off"] = off
            result[f"{factor}_first_ms"] = None if when is None else 20*when
            if idx is not None:
                result[f"{factor}_effect_mrad"] = 1000*float(change[idx].max())
        if idx is not None:
            joint = int(np.argmax(gap[idx]))
            require(joint in PITCH, "Unexpected non-pitch intervention")
            side = int(joint >= 6)
            tx, base_action = torch.from_numpy(packet[idx:idx+1]), torch.from_numpy(base[idx:idx+1])
            diagnostics = {}
            for name in ("lead", arm):
                d = heads[name].diagnose(tx, base_action)
                err = np.max(np.abs((d["action"].numpy()[0]-actions[name][idx])*scale))
                require(err <= 1.e-4, f"Trigger reconstruction differs for {name}")
                diagnostics[name] = d
            result.update(first_tick=10*idx, first_mrad=float(gap[idx, joint])*1000, joint=joint,
                          foot=("left", "right")[side], near_m=float(edges[idx, 0]), far_m=float(edges[idx, 1]),
                          **details(heads[arm], diagnostics[arm], diagnostics["lead"], side))
        results.append(result)
    return results


def join(root, ref, index, results):
    def telemetry(row):
        path = root/"eval"/row["csv"]
        check(path, row["csv_sha256"])
        data = read_csv(path)
        require(len(data) == row["ticks"], "Wrong native episode length")
        return data

    origin = telemetry(ref)
    seed = ref["actor"].split("_")[1]
    for item in results:
        row = index[item["arm"]+"_"+seed, ref["case"]]
        change = native_difference(origin, telemetry(row))
        onset, command = change["csv_end_ms"], item["first_ms"]
        lag = None if onset is None or command is None else onset-command
        actuator_ms = int(ref["flags"][ref["flags"].index("--actuator-ms")+1])
        result = dict(seed=seed, case=ref["case"], scene=ref["scene"],
                      profile="noise" if ref.get("stress") else ref["profile"],
                      lead_csv_sha256=ref["csv_sha256"], csv_sha256=row["csv_sha256"], **item,
                      **change, actuator_ms=actuator_ms, csv_lag_ms=lag,
                      earlier_native=lag is not None and lag < actuator_ms+2,
                      lead_passed=ref["passed"], passed=row["passed"], lead_clean=ref["clean_pass"],
                      clean=row["clean_pass"], lead_fall=ref["fall"], fall=row["fall"])
        for factor in FACTORS_BY_NAME:
            off = result.get(factor+"_off")
            if off:
                other = index[off+"_"+seed, ref["case"]]
                result[f"{factor}_pass_delta"] = int(row["passed"])-int(other["passed"])
        yield result


def summarize(rows):
    changed = [r for r in rows if r["first_ms"] is not None]
    lags = [r["csv_lag_ms"] for r in changed if r["csv_lag_ms"] is not None]
    return dict(n=len(rows), changed=len(changed), native_changed=sum(r["csv_end_ms"] is not None for r in rows),
                earlier_native=sum(r["earlier_native"] for r in rows),
                median_first_ms=float(np.median([r["first_ms"] for r in changed])) if changed else None,
                native_lag_ms=[min(lags), max(lags)] if lags else None,
                risk_reduced=sum(r["weight"] < 1. for r in changed),
                risk_zero=sum(r["weight"] == 0. for r in changed),
                blocked_some=sum(r.get("blocked", 0) > 0 for r in changed),
                full_request_exceeds_slew=sum(r.get("full_request_exceeds_slew", False) for r in changed),
                optimum_excluded=sum(r.get("optimum_excluded", False) for r in changed),
                constraint_changed_first=sum(r.get("constraint_changed_first", False) for r in changed),
                passed=sum(r["passed"] for r in rows),
                gained=sum(r["passed"] and not r["lead_passed"] for r in rows),
                lost=sum(r["lead_passed"] and not r["passed"] for r in rows),
                clean_gained=sum(r["clean"] and not r["lead_clean"] for r in rows),
                clean_lost=sum(r["lead_clean"] and not r["clean"] for r in rows))


def aggregate(rows):
    parts = {"primary_gap": [r for r in rows if r["scene"] == "gap" and r["profile"] != "noise"],
             "noise_gap": [r for r in rows if r["scene"] == "gap" and r["profile"] == "noise"],
             "non_gap": [r for r in rows if r["scene"] != "gap"]}
    by_arm = {k: {arm: summarize([r for r in part if r["arm"] == arm]) for arm in ARMS}
              for k, part in parts.items()}
    primary = [r for r in parts["primary_gap"] if r["arm"] == "horizon"]
    keys = ("seed", "case", "lead_passed", "passed", "first_ms", "csv_end_ms", "foot", "first_mrad",
            "radius_mm", "weight", "intent_mrad", "request_mrad", "assist_mrad", "issued_reach_mrad",
            "choice", "blocked", "constraint_changed_first", "benefit_vs_zero",
            "risk_pass_delta", "resid_pass_delta", "mpc_pass_delta")
    flips = [{k: r.get(k) for k in keys} for r in primary if r["passed"] != r["lead_passed"]]
    switches = {}
    for factor in FACTORS_BY_NAME:
        for arm in ARMS:
            off = without(arm, factor)
            if off:
                part = [r for r in parts["primary_gap"] if r["arm"] == arm]
                changes = [r[f"{factor}_pass_delta"] for r in part]
                switches[arm+"_vs_"+off] = dict(factor=factor, n=len(part), gained=changes.count(1),
                                                lost=changes.count(-1),
                                                changed=sum(r[f"{factor}_first_ms"] is not None for r in part))
    return dict(by_arm=by_arm, primary_switches=switches, horizon_primary_flips=flips)


def run(root, build, review):
    torch.set_num_threads(1)
    folder = root/"eval"
    source = folder/"summary.json"
    digest = sha(source)
    report = read(source)
    check(folder/"matrix.json", report["matrix_sha256"])
    protocol = read(folder/"matrix.json")["protocol"]
    require(report["complete"] and set(report["models"]) == ev.ACTORS and protocol["cases"] == ev.matrix(),
            "Incomplete or changed Horizon matrix")
    ev.stride.old.audit.check_order(report["episodes"], ev.ACTORS, protocol["cases"])
    for key in ev.NATIVE:
        check(build/key, protocol["hashes"][key])
    index = {(r["actor"], r["case"]): r for r in report["episodes"]}
    rows = []
    for seed in ("s1", "s2"):
        sessions, heads = load_models(root, review, report["models"], seed)
        for c in protocol["cases"]:
            if c["split"] != "holdout":
                continue
            ref = index["lead_"+seed, c["case"]]
            results = replay(root, build, report["models"], ref, sessions, heads)
            rows.extend(join(root, ref, index, results))
            if len(rows) % 42 == 0:
                print("Compared", len(rows)//len(ARMS), "Lead trajectories", flush=True)
    check(source, digest)
    require(len(rows) == 336, "Expected 48 common histories and seven comparisons")
    output = review/"divergence.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        schema=1, source_sha256=sha(Path(__file__)), summary_sha256=digest, matrix_sha256=report["matrix_sha256"],
        csv_sha256=sha(output), histories=48, comparisons=len(rows), threshold_rad=EPS_RAD,
        method="First max absolute scaled target change strictly above threshold on the replayed Lead history. "
               "Diagnostics describe the largest-changing foot. Factor-off differences retain other switches. "
               "Later same-history commands are counterfactual, not the candidate's actual closed-loop inputs.",
        timing="Decision timestamps precede integration. CSV start/end bracket the first unequal numeric row "
               "on the common native prefix. Lag uses its end time minus first_ms. A lag below actuator_ms+2 "
               "is flagged, not rejected. Subthreshold changes and rounding may precede the decision. "
               "Position threshold is 1 mm.",
        interpretation="Counts of reduced weights and binding constraints describe the first changed decision. "
                       "A blocked candidate need not change the optimal first command. Pass changes use paired "
                       "native results only and do not establish that one decision determined the outcome.",
        **aggregate(rows))
    write_json(review/"divergence.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--review", type=Path, default=REVIEW)
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--jobs", type=int, choices=(1,), default=1)
    args = p.parse_args()
    print(run(args.root, args.build_dir, args.review)["by_arm"]["primary_gap"])
