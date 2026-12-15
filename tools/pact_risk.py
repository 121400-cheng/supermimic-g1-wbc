"""First-action risk for the G1 Pact candidate optimizer, trained only on Strata."""

from __future__ import annotations
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_strata/eval")
SUMMARY = "a78ff10323c433d7e3907e0061ae3a5ee37507530eb38120096586cecb0f6bf2"
HEADER = Path("tools/pact_rt/risk.hpp")
REPORT = Path("review/g1-pact/risk.json")
KEYS = "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p chosenZ extension rot_r rot_p stance_rise rise".split()
TARGETS = ("fall", "fail", "collision")


def initial(r, root):
    def read(k):
        data = (root / r[k]).read_bytes()
        require(sha256(data).hexdigest() == r[k + "_sha256"], "Changed " + k)
        return data

    diag = csv.DictReader(io.StringIO(read("diag").decode("ascii")))
    first = next((d for d in diag if int(d["stage"])), None)
    if first is None:
        return None
    i = int(first["tick"])
    leg = int(first["leg"])
    require(
        leg in (0, 1)
        and leg == int(first["trigger"]) == int(first["adaptive"])
        and float(first["elapsed"]) == 0
        and int(first["skip"]) == 0,
        "Unmatched first action",
    )
    state = read("csv").splitlines()
    pose = read("pose")
    require(
        len(state) == r["ticks"] + 1 and len(pose) == (r["ticks"] + 1) * 37 * 8,
        "Pose/physics mismatch",
    )
    h = sha256(pose[: (i + 1) * 37 * 8])
    h.update(b"\n".join(state[: i + 1]))
    side = ("left", "right")[leg]
    col = state[0].split(b",").index((side + "_wall").encode())
    # A new ipsilateral wall onset up to 220 ms from the first accepted send.
    wall = np.array(
        [float(line.split(b",")[col]) > 0 for line in state[max(1, i) : i + 111]]
    )
    if i == 0:
        wall = np.r_[False, wall]
    collision = int(np.any(wall[1:] & ~wall[:-1]))
    x = [float(first[k]) for k in KEYS]
    require(np.isfinite(x).all(), "Nonfinite candidate")
    return dict(
        tick=i,
        foot=leg,
        prefix=h.hexdigest(),
        eta=float(first["eta"]),
        initialZ=float(first["initialZ"]),
        ref_rise=float(first["ref_rise"]),
        variant=int(first["variant"]),
        tested=int(first["tested"]),
        feasible=int(first["feasible"]),
        x=x,
        y=[int(r["fall"]), int(not r["passed"]), collision],
        already=bool(wall[0]),
        observed_ms=(len(wall) - 1) * 2,
    )


def match(a, b):
    require(
        all(
            a[k] == b[k]
            for k in ("tick", "foot", "prefix", "eta", "initialZ", "ref_rise")
        )
        and a["x"][1:8] == b["x"][1:8],
        "Unmatched preaction history",
    )
    if a["variant"]:
        return "phase_changed"
    if not min(a["feasible"], b["feasible"]):
        return "missing_search"
    require(
        a["x"][8] == a["initialZ"] and abs(a["x"][-1] - a["ref_rise"]) < 1e-4,
        "Wrong base pose",
    )
    return None


def load():
    check(ROOT / "summary.json", SUMMARY)
    data = json.loads((ROOT / "summary.json").read_bytes())
    check(ROOT / "matrix.json", data["matrix_sha256"])
    audit = json.loads((ROOT.parent / "audit.json").read_bytes())
    require(
        data["complete"]
        and len(data["episodes"]) == 800
        and audit["native_regenerated"]
        and audit["summary_sha256"] == SUMMARY
        and audit["matrix_sha256"] == data["matrix_sha256"],
        "Incomplete Strata",
    )
    index = {(r["actor"], r["case"]): r for r in data["episodes"]}
    pairs = []
    dropped = []
    for r in data["episodes"]:
        if r["scene"] != "gap" or not r["actor"].startswith("phase_"):
            continue
        seed = r["actor"][-2:]
        base = initial(r, ROOT)
        choice = initial(index["body_" + seed, r["case"]], ROOT)
        meta = dict(course=r["course"], case=r["case"], seed=seed)
        require(bool(base) == bool(choice), "Only one plan accepted")
        reason = match(base, choice) if base else "no_action"
        if reason:
            dropped.append(dict(**meta, reason=reason))
        else:
            mask = not (
                base["already"]
                or choice["already"]
                or min(base["observed_ms"], choice["observed_ms"]) != 220
            )
            pairs.append(dict(**meta, base=base, choice=choice, collision_known=mask))
    require(len(pairs) + len(dropped) == 76, "Missing conditions")
    return pairs, dropped


# Distances are dimensionless. Clearance and fore are mm, motor angles rad and
# timing ms. The last but one feature is stance lead relative to swing rise.
SCALE = np.array(
    [
        7.0,
        36.0,
        0.13,
        0.32,
        0.36,
        0.36,
        0.17,
        0.09,
        12.0,
        0.010,
        0.013,
        0.009,
        10.0,
        17.0,
    ]
)
PRIOR = 0.23
BANDS = (0.48, 0.72, 1.0, 1.38)
PENALTY = np.array([0.46, 0.18, 0.16, 0.20])


def table(pairs):
    count = Counter(p["course"] for p in pairs)
    visible = Counter(p["course"] for p in pairs if p["collision_known"])
    samples = []
    for p in pairs:
        course = p["course"]
        for arm in ("base", "choice"):
            row = p[arm]
            x = row["x"].copy()
            x[12] -= x[13]
            samples.append(
                x
                + [
                    0.5 / count[course],
                    0.5 / visible[course] if p["collision_known"] else 0.0,
                ]
                + row["y"]
            )
    return np.array(samples)


def queries(pairs):
    return np.array([p[a]["x"] for p in pairs for a in ("base", "choice")])


def estimate(samples, query, h):
    x = np.array(query, float, copy=True)
    x[:, 12] -= x[:, 13]
    distance = np.mean(((x[:, None, :] - samples[None, :, :14]) / SCALE) ** 2, axis=2)
    affinity = np.exp(-0.5 * distance / (h * h))
    weight = affinity[:, :, None] * samples[None, :, [14, 14, 15]]
    denom = weight.sum(axis=1) + PRIOR
    risk = (np.sum(weight * samples[None, :, 16:], axis=1) + 0.5 * PRIOR) / denom
    uncertainty = 1.0 - (1.0 - PRIOR / np.min(denom, axis=1)) * np.exp(
        -0.5 * np.min(distance, axis=1) / (h * h)
    )
    return np.column_stack([risk, uncertainty])


def penalty(candidate, base):
    return np.maximum(candidate - base, 0.0) @ PENALTY


def folds(pairs):
    for key in sorted({p["course"] for p in pairs}):
        yield (
            key,
            [p for p in pairs if p["course"] != key],
            [p for p in pairs if p["course"] == key],
        )


def errors(valid, outputs):
    targets = table(valid)[:, 16:]
    squared = (targets - outputs[:, :3]) ** 2
    visible = np.repeat([p["collision_known"] for p in valid], 2)
    values = squared.mean(axis=0)
    values[2] = squared[visible, 2].mean() if visible.any() else np.nan
    return values


def choose(pairs):
    scores = []
    for _, train, valid in folds(pairs):
        x = queries(valid)
        samples = table(train)
        scores.append([errors(valid, estimate(samples, x, h)) for h in BANDS])
    brier = np.nanmean(scores, axis=0).mean(axis=1)
    return BANDS[np.argmin(brier)], brier.tolist()


def header(pairs, h):
    def enc(v):
        return ",".join(format(t, ".17g") for t in v)

    rows = "\n".join("        {" + enc(row) + "}," for row in table(pairs))
    native = r"""#pragma once
#include <algorithm>
#include <cmath>

// Generated by tools.pact_risk from matched Strata first actions.
// Numeric inputs only. fore_mm and clearance_mm use millimetres, angles
// radians, timing milliseconds. Upper bounds on authority remain mandatory.
namespace pact {
struct Estimate {
    double fall{}, fail{}, collision{}, uncertainty{};
};

inline Estimate risk(double fore_mm,double drift_mm,double tilt_rad,double hazard,
                     double slow,double next_risk,double vx600,double pair_p,
                     double clearance_mm,double extension_rad,double roll_rad,
                     double pitch_rad,double stance_rise_ms,double rise_ms) noexcept {
    const double x[]={fore_mm,drift_mm,tilt_rad,hazard,slow,next_risk,vx600,pair_p,
        clearance_mm,extension_rad,roll_rad,pitch_rad,stance_rise_ms-rise_ms,rise_ms};
    for(double a:x)if(!std::isfinite(a))return {1.,1.,1.,1.};
    constexpr double scale[]={@@SCALE@@};
    constexpr double h=@@H@@,prior=@@PRIOR@@;
    // Matched candidates. Separate route-balanced weights for instability and
    // observable ipsilateral new wall onsets. No model or route ID input.
    constexpr static double samples[][19]={
@@ROWS@@
    };
    double fall=.5*prior,fail=.5*prior,collision=.5*prior;
    double total=prior,observed=prior,nearest=0.;
    for(const auto& row:samples){
        double d=0.;
        for(int i=0;i<14;++i){
            const double z=(x[i]-row[i])/scale[i];
            d+=z*z;
        }
        const double k=std::exp(-.5*d/(14.*h*h));
        nearest=std::max(nearest,k);
        const double w=k*row[14],v=k*row[15];
        total+=w;observed+=v;
        fall+=w*row[16];fail+=w*row[17];collision+=v*row[18];
    }
    return {fall/total,fail/total,collision/observed,
        1.-nearest*(1.-prior/std::min(total,observed))};
}

// One-sided regularizer, no credit for estimated improvements off policy.
inline double penalty(const Estimate& c,const Estimate& b) noexcept {
    const double delta[]={c.fall-b.fall,c.fail-b.fail,c.collision-b.collision,
                          c.uncertainty-b.uncertainty};
    constexpr double w[]={@@PENALTY@@};
    double value=0.;
    for(int i=0;i<4;++i){
        if(!std::isfinite(delta[i]))return 1.;
        value+=w[i]*std::max(0.,delta[i]);
    }
    return std::min(1.,value);
}
} // namespace pact
"""
    return (
        native.replace("@@SCALE@@", enc(SCALE))
        .replace("@@PENALTY@@", enc(PENALTY))
        .replace("@@PRIOR@@", str(PRIOR))
        .replace("@@H@@", str(h))
        .replace("@@ROWS@@", rows)
    ).encode("ascii")


def freeze():
    pairs, dropped = load()
    h, curve = choose(pairs)
    raw = header(pairs, h)
    HEADER.parent.mkdir(parents=True, exist_ok=True)
    if HEADER.exists():
        require(HEADER.read_bytes() == raw, "Refuse to mutate frozen model")
    else:
        HEADER.write_bytes(raw)
    print("Pact", len(pairs), len(dropped), h, curve, sha(HEADER))
    return pairs, dropped, h, curve


def verify_history(pairs):
    rows = json.loads((ROOT / "summary.json").read_bytes())["episodes"]
    index = {(r["actor"], r["case"]): r for r in rows}
    departures = []
    for pair in pairs:
        phase = index["phase_" + pair["seed"], pair["case"]]
        landing = index["landing_" + pair["seed"], pair["case"]]
        a = pair["base"]
        b = initial(landing, ROOT)
        require(
            b is not None
            and all(a[k] == b[k] for k in ("tick", "foot", "eta", "prefix"))
            and a["x"][:4] == b["x"][:4]
            and a["x"][13] == b["x"][13],
            "Different initial plan",
        )
        if (
            phase["csv_sha256"] == landing["csv_sha256"]
            and phase["pose_sha256"] == landing["pose_sha256"]
        ):
            continue
        paths = [
            (ROOT / r["csv"]).read_bytes().splitlines()[1:] for r in (phase, landing)
        ]
        first = next(
            (j for j, (a1, b1) in enumerate(zip(*paths)) if a1 != b1),
            min(map(len, paths)),
        )
        poses = [
            np.frombuffer((ROOT / r["pose"]).read_bytes(), dtype="<f8").reshape(-1, 37)
            for r in (phase, landing)
        ]
        stop = a["tick"] + 110
        require(
            first >= stop
            and np.array_equal(poses[0][: stop + 1], poses[1][: stop + 1]),
            "Changed immediate base",
        )
        changed = next(
            (
                r
                for r in csv.DictReader(
                    io.StringIO((ROOT / phase["diag"]).read_text(encoding="ascii"))
                )
                if int(r["stage"]) > 0
                and float(r["elapsed"]) == 0
                and int(r["variant"]) != 0
            ),
            None,
        )
        require(
            changed and stop <= int(changed["tick"]) <= first,
            "Unexplained base divergence",
        )
        departures.append(
            dict(
                case=pair["case"],
                seed=pair["seed"],
                first_action=a["tick"],
                changed_plan=int(changed["tick"]),
                changed_variant=int(changed["variant"]),
                first_csv_difference=first,
                phase_y=a["y"],
                landing_y=b["y"],
            )
        )
    return dict(
        matched=len(pairs),
        whole_trace_equal=len(pairs) - len(departures),
        later_departures=departures,
    )


def constant(samples):
    mass = samples[:, [14, 14, 15]]
    return (np.sum(mass * samples[:, 16:], axis=0) + 0.5 * PRIOR) / (
        mass.sum(axis=0) + PRIOR
    )


def outside(pairs):
    result = {}
    for course, train, valid in folds(pairs):
        h, curve = choose(train)
        sample = table(train)
        values = estimate(sample, queries(valid), h)
        prior = constant(sample)
        for i, p in enumerate(valid):
            a, b = values[2 * i : 2 * i + 2]
            p["oof"] = dict(
                base=a.tolist(),
                choice=b.tolist(),
                constant=prior.tolist(),
                penalty=float(penalty(b, a)),
            )
        score = errors(valid, values)
        ref = errors(valid, np.tile(prior, (len(values), 1)))
        frozen = errors(valid, np.repeat(values[::2], 2, axis=0))
        result[course] = dict(
            train_courses=len({p["course"] for p in train}),
            pairs=len(valid),
            h=h,
            curve=curve,
            scores={
                k: dict(
                    brier=float(score[i]),
                    constant=float(ref[i]),
                    copy_base=float(frozen[i]),
                )
                for i, k in enumerate(TARGETS)
                if np.isfinite(score[i])
            },
        )
    return result


def auc(y, p):
    a = p[y == 1]
    b = p[y == 0]
    if not len(a) or not len(b):
        return None
    d = a[:, None] - b
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def summarize(pairs, folds):
    summary = {}
    for j, k in enumerate(TARGETS):
        rows = [p for p in pairs if k != "collision" or p["collision_known"]]
        y = np.array([[p[a]["y"][j] for a in ("base", "choice")] for p in rows])
        pred = np.array([[p["oof"][a][j] for a in ("base", "choice")] for p in rows])
        change = y[:, 1] - y[:, 0]
        delta = pred[:, 1] - pred[:, 0]
        by_route = [c["scores"][k] for c in folds.values() if k in c["scores"]]
        per_route = {
            key: float(np.mean([s[key] for s in by_route]))
            for key in ("brier", "constant", "copy_base")
        }
        summary[k] = dict(
            pairs=len(rows),
            base_events=int(y[:, 0].sum()),
            candidate_events=int(y[:, 1].sum()),
            outcome=float(y.mean()),
            forecast=float(pred.mean()),
            auc=auc(y, pred),
            course=per_route,
            courses=len(by_route),
            improved_courses=sum(s["brier"] < s["constant"] for s in by_route),
            contrasts=int(np.count_nonzero(change)),
            candidate_worse=int(sum(change > 0)),
            candidate_better=int(sum(change < 0)),
            correct_sign=int(np.sum(change * delta > 0)),
            wrong_sign=int(np.sum(change * delta < 0)),
            tie=int(np.sum((change != 0) & (delta == 0))),
            delta_rmse=float(np.mean((delta - change) ** 2) ** 0.5),
        )
    return summary


def native(samples, x, h):
    source = r"""
#include "tools/pact_rt/risk.hpp"
#include <cstdio>
#include <limits>
int main(){
    double x[14];
    pact::Estimate base{};
    int tick=0;
    while(std::fread(x,sizeof(double),14,stdin)==14){
        auto a=pact::risk(x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11],x[12],x[13]);
        if(!(tick++%2))base=a;
        double y[]={a.fall,a.fail,a.collision,a.uncertainty,pact::penalty(a,base)};
        if(std::fwrite(y,sizeof(double),5,stdout)!=5)return 2;
    }
    const auto bad=std::numeric_limits<double>::quiet_NaN();
    const auto fail=pact::risk(1.,2.,.1,.3,.5,.3,.7,.8,bad,.02,-.01,.01,70.,70.);
    if(fail.fall!=1. || fail.fail!=1. || fail.collision!=1. || fail.uncertainty!=1.
        || pact::penalty({bad,0.,0.,0.},base)!=1.)return 3;
}
"""
    extra = np.random.default_rng(701).uniform(
        x.min(0) - 0.5 * SCALE, x.max(0) + 0.5 * SCALE, size=(2048, 14)
    )
    batch = np.vstack([x, extra])
    pred = estimate(samples, batch, h)
    base = np.repeat(pred[::2], 2, axis=0)
    expected = np.column_stack([pred, penalty(pred, base)])
    with tempfile.TemporaryDirectory(prefix="pact-risk-") as d:
        exe = Path(d) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Werror",
                "-I.",
                "-x",
                "c++",
                "-",
                "-o",
                exe,
            ],
            input=source.encode(),
            timeout=60,
            check=True,
        )
        raw = subprocess.run(
            [exe],
            input=batch.astype("<f8").tobytes(),
            stdout=subprocess.PIPE,
            timeout=20,
            check=True,
        ).stdout
    actual = np.frombuffer(raw, dtype="<f8").reshape(-1, 5)
    error = float(np.max(np.abs(actual - expected)))
    require(
        error < 1.0e-12 and np.all((actual >= 0) & (actual <= 1)),
        "C++ estimate mismatch",
    )
    return dict(points=len(batch), columns=5, peak_error=error, invalid_checked=True)


def report(pairs, dropped, h, curve):
    base = verify_history(pairs)
    sample = table(pairs)
    query = queries(pairs)
    final = estimate(sample, query, h)
    held = outside(pairs)
    for i, p in enumerate(pairs):
        a, b = final[2 * i : 2 * i + 2]
        p.update(
            pred_base=a.tolist(), pred_choice=b.tolist(), penalty=float(penalty(b, a))
        )
        if not p["collision_known"]:
            p["masked"] = "already_in_contact" if p["base"]["already"] else "truncated"
    check(ROOT / "summary.json", SUMMARY)
    return dict(
        source_sha256=sha(Path(__file__)),
        summary_sha256=SUMMARY,
        matrix_sha256=sha(ROOT / "matrix.json"),
        header_sha256=sha(HEADER),
        matched=len(pairs),
        dropped=dropped,
        landing_base=base,
        features=KEYS,
        scales=SCALE.tolist(),
        stance_relative=True,
        targets=TARGETS,
        h=h,
        grid=BANDS,
        selection_brier=curve,
        prior_mass=PRIOR,
        penalty_weights=PENALTY.tolist(),
        folds=held,
        scores=summarize(pairs, held),
        cpp=native(sample, query, h),
        pairs=pairs,
        design="Grouped nested holdout over complete historical Strata routes. Phase vs Body matched at first action. Full-trace fall and failure. New same-foot wall onsets within 220 ms, masked during ongoing contact or early termination.",
        limits="State risks learned from selected plans only. Correlated route variants. Counterfactual action rankings are weakly identified. Later interventions affect full-trace endpoints. Coverage is not a confidence interval. No hardware data.",
    )


if __name__ == "__main__":
    doc = report(*freeze())
    write_json(REPORT, doc)
    print(doc["scores"], doc["cpp"], doc["landing_base"])
