"""Continuous first-plan authority from historical Tempo endpoint risks."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import subprocess
import tempfile

import numpy as np

from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_tempo/eval")
SUMMARY = "2782ac36067afac25daf36afdd9de8ffcc5b96cab720c59db61b770eb706375a"
RT = Path("tools/strata_rt/adapt.hpp")
REPORT = Path("review/g1-strata/adapt.json")
ARMS = ("balance", "landing", "smooth")
KEYS = "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p".split()
SCALES = np.array([5.0, 27.0, 0.105, 0.21, 0.34, 0.30, 0.14, 0.065])
BAND = (0.55, 0.80, 1.15, 1.65)
PRIOR = 0.20


def initial(r):
    def read(k):
        raw = (ROOT / r[k]).read_bytes()
        require(sha256(raw).hexdigest() == r[k + "_sha256"], "Modified " + k)
        return raw

    raw = read("diag")
    alarm = next(
        (
            d
            for d in csv.DictReader(io.StringIO(raw.decode("ascii")))
            if int(d["stage"]) and not float(d["elapsed"])
        ),
        None,
    )
    if alarm is None:
        return None
    i = int(alarm["tick"])
    require(
        int(alarm["leg"]) == int(alarm["trigger"]) == int(alarm["adaptive"]) >= 0
        and int(alarm["skip"]) == 0,
        "Unmatched first action",
    )
    x = [float(alarm[k]) for k in KEYS]
    require(np.isfinite(x).all(), "Nonfinite state")
    # Pose t is before integration. CSV row t is after integration.
    h = sha256(read("pose")[: (i + 1) * 37 * 8])
    h.update(b"\n".join(read("csv").splitlines()[: i + 1]))
    return dict(
        tick=i,
        foot=int(alarm["leg"]),
        eta=float(alarm["eta"]),
        prefix=h.hexdigest(),
        x=x,
    )


def load():
    check(ROOT / "summary.json", SUMMARY)
    raw = json.loads((ROOT / "summary.json").read_bytes())
    check(ROOT / "matrix.json", raw["matrix_sha256"])
    audit = json.loads((ROOT.parent / "audit.json").read_bytes())
    require(
        raw["complete"]
        and audit["native_regenerated"]
        and audit["summary_sha256"] == SUMMARY
        and len(raw["episodes"]) == 630,
        "Unverified predecessor",
    )
    index = {(r["actor"], r["case"]): r for r in raw["episodes"]}
    pairs = []
    absent = []
    for r in raw["episodes"]:
        if not r["actor"].startswith("smooth_") or r["scene"] != "gap":
            continue
        seed = r["actor"][-2:]
        rows = [index[arm + "_" + seed, r["case"]] for arm in ARMS]
        starts = [initial(row) for row in rows]
        y = [int(z["fall"]) for z in rows] + [int(not z["passed"]) for z in rows]
        item = dict(course=r["course"], case=r["case"], seed=seed, y=y)
        if not any(starts):
            absent.append(item)
            continue
        require(all(starts), "Missing peer")
        s = starts[-1]
        for a in starts[:-1]:
            require(
                all(a[k] == s[k] for k in ("tick", "foot", "eta", "prefix"))
                and a["x"][:4] == s["x"][:4],
                "Inconsistent intervention prefix",
            )
        pairs.append(dict(**item, **s))
    require(len(pairs) + len(absent) == 66, "Missing gaps")
    return pairs, absent


def kernel(rows):
    n = Counter(r["course"] for r in rows)
    x = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows], float)
    return x, y, np.array([1.0 / n[r["course"]] for r in rows])


def infer(train, queries, h):
    x, y, mass = kernel(train)
    d = np.mean(((queries[:, None, :] - x[None, :, :]) / SCALES) ** 2, axis=2)
    w = np.exp(-0.5 * d / (h * h)) * mass
    denom = w.sum(1) + PRIOR
    unknown = PRIOR / denom
    p = (w @ y + PRIOR * 0.5) / denom[:, None]
    loss = 0.75 * p[:, :3] + 0.25 * p[:, 3:]
    response = loss[:, 1] - loss[:, 0]
    # Smooth is not a scalar interpolation. Divergence informs uncertainty.
    disagreement = np.ptp(y[:, :3], axis=1) * 0.75 + np.ptp(y[:, 3:], axis=1) * 0.25
    u = (w @ disagreement + PRIOR) / denom
    z = 4.5 - 5.5 * loss[:, 1] - 7.0 * response - 1.5 * u
    authority = 1.0 / (1.0 + np.exp(-z))
    return np.column_stack([authority, unknown, u, p])


def choose(rows):
    tests = []
    for c in sorted({r["course"] for r in rows}):
        train = [r for r in rows if r["course"] != c]
        x, y, _ = kernel([r for r in rows if r["course"] == c])
        tests.append([np.mean((infer(train, x, h)[:, 3:] - y) ** 2) for h in BAND])
    scores = np.mean(tests, axis=0)
    return BAND[np.argmin(scores)], scores.tolist()


def header(train, h):
    x, y, w = kernel(train)
    table = np.column_stack([x, w, y])

    def encode(row):
        return ",".join(format(v, ".17g") for v in row)

    body = "\n".join("    {" + encode(row) + "}," for row in table)
    return (
        """#pragma once
#include <algorithm>
#include <array>
#include <cmath>

// Generated by tools.strata_adapt. Query once on the first accepted plan.
// Preserve this value for the full plan. No runtime plant feedback or route id.
namespace strata {
struct Estimate {
    double authority{}, prior_fraction{}, uncertainty{};
    std::array<double,6> risk{};
};

inline Estimate evaluate(const std::array<double,8>& x) noexcept {
    for(double v:x) if(!std::isfinite(v))return {0.,1.,1.,{}};
    constexpr double unit[]={"""
        + encode(SCALES)
        + """};
    constexpr double h="""
        + repr(h)
        + """, prior="""
        + repr(PRIOR)
        + """;
    // State, inverse number of samples per course, then falls and failures
    // in Balance, Landing and Smooth. Courses are weighted equally.
    constexpr static double samples[][15]={
"""
        + body
        + """
    };
    Estimate result;
    result.risk.fill(.5*prior);
    double mass=prior;
    double uncertainty=prior;
    for(const auto& row:samples){
        double total=0.;
        for(int i=0;i<8;++i){
            const double z=(x[i]-row[i])/unit[i];
            total+=z*z;
        }
        const double w=row[8]*std::exp(-.5*total/(8.*h*h));
        mass+=w;
        for(int j=0;j<6;++j)result.risk[j]+=w*row[9+j];
        auto spread=[&](int k){
            return std::max({row[k],row[k+1],row[k+2]})-std::min({row[k],row[k+1],row[k+2]});
        };
        uncertainty+=w*(.75*spread(9)+.25*spread(12));
    }
    for(auto& p:result.risk)p/=mass;
    result.prior_fraction=prior/mass;
    result.uncertainty=uncertainty/mass;
    const auto cost=[&](int k){return .75*result.risk[k]+.25*result.risk[k+3];};
    const double z=4.5-5.5*cost(1)-7.*(cost(1)-cost(0))-1.5*result.uncertainty;
    result.authority=1./(1.+std::exp(-z));
    return result;
}

inline double authority(double fore_mm,double drift_mm,double tilt_rad,double hazard,
                         double slow,double next_risk,double vx600,double pair_p) noexcept {
    return evaluate({fore_mm,drift_mm,tilt_rad,hazard,slow,next_risk,vx600,pair_p}).authority;
}
} // namespace strata
"""
    ).encode()


def freeze():
    rows, absent = load()
    h, scores = choose(rows)
    raw = header(rows, h)
    RT.parent.mkdir(parents=True, exist_ok=True)
    if RT.exists():
        require(raw == RT.read_bytes(), "Frozen controller changed")
    else:
        RT.write_bytes(raw)
    print(len(rows), len(absent), h, scores, sha(RT))
    return rows, absent, h, scores


def scores(y, p, baseline):
    """Each row represents one accepted intervention, not one 500 Hz tick."""
    score = {}
    for k, label in enumerate(("fall", "not_passed")):
        for i, arm in enumerate(ARMS):
            target = y[:, 3 * k + i]
            estimate = p[:, 3 * k + i]
            b = baseline[:, 3 * k + i]
            score[arm + "_" + label] = dict(
                count=int(target.sum()),
                mean=float(estimate.mean()),
                brier=float(np.mean((target - estimate) ** 2)),
                constant=float(np.mean((target - b) ** 2)),
                mean_absolute_error=float(np.abs(target - estimate).mean()),
            )
    return score


def outside(rows):
    """Nested leave-course-out. Both policy seeds and every link stay together."""
    pred = np.zeros((len(rows), 9))
    baseline = np.zeros((len(rows), 6))
    reports = {}
    courses = sorted(set(r["course"] for r in rows))
    for c in courses:
        train = [r for r in rows if r["course"] != c]
        ids = [k for k, r in enumerate(rows) if r["course"] == c]
        x, y, _ = kernel([rows[k] for k in ids])
        h, curve = choose(train)
        pred[ids] = infer(train, x, h)
        _, reference, mass = kernel(train)
        prior = (mass @ reference + PRIOR * 0.5) / (mass.sum() + PRIOR)
        baseline[ids] = prior
        reports[c] = dict(
            rows=len(ids),
            train_courses=len(courses) - 1,
            h=h,
            curve=curve,
            scores=scores(y, pred[ids, 3:], baseline[ids]),
        )
    _, outcomes, _ = kernel(rows)
    report = scores(outcomes, pred[:, 3:], baseline)
    for label, r in report.items():
        by_route = [v["scores"][label] for v in reports.values()]
        r["course_brier"] = float(np.mean([e["brier"] for e in by_route]))
        r["course_constant"] = float(np.mean([e["constant"] for e in by_route]))
    return pred, reports, report


def uncertainty(pred, y):
    unstable = (np.ptp(y[:, :3], axis=1) > 0) | (np.ptp(y[:, 3:], axis=1) > 0)

    def group(mask):
        return dict(
            samples=int(mask.sum()),
            disagreements=int(unstable[mask].sum()),
            mean=float(pred[mask, 2].mean()) if mask.any() else None,
            brier=float(np.mean((pred[mask, 3:] - y[mask]) ** 2))
            if mask.any()
            else None,
        )

    order = np.argsort(pred[:, 2], kind="stable")
    low = np.zeros(len(y), dtype=bool)
    low[order[: len(y) // 2]] = True
    return dict(
        lower_half=group(low),
        upper_half=group(~low),
        observed_disagreement=group(unstable),
        agreement=group(~unstable),
    )


def verify(rows, h):
    code = r"""
#include "tools/strata_rt/adapt.hpp"
#include <cstdio>
#include <limits>
int main(){
    using Input=std::array<double,8>;
    Input x{};
    while(std::fread(x.data(),sizeof(double),8,stdin)==8){
        const auto p=strata::evaluate(x);
        const auto a=strata::authority(x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]);
        if(a!=p.authority || !(a>=0. && a<=1.))return 1;
        std::array<double,9> v{a,p.prior_fraction,p.uncertainty};
        std::copy(p.risk.begin(),p.risk.end(),v.begin()+3);
        for(double n:v)if(!(n>=0 && n<=1.))return 2;
        if(std::fwrite(v.data(),sizeof(double),9,stdout)!=9)return 3;
    }
    for(int k=0;k<8;++k){
        x.fill(0.); x[k]=std::numeric_limits<double>::quiet_NaN();
        if(strata::evaluate(x).authority!=0.)return 4;
    }
}
"""
    x, _, _ = kernel(rows)
    random = np.random.default_rng(3171)
    points = np.vstack(
        [x, x[:1], random.uniform(x.min(0) - SCALES, x.max(0) + SCALES, (4096, 8))]
    )
    with tempfile.TemporaryDirectory() as t:
        probe = Path(t) / "probe"
        subprocess.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-I.",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-",
                "-o",
                probe,
            ],
            input=code.encode(),
            timeout=60,
            check=True,
        )
        out = subprocess.run(
            [probe],
            input=points.astype("<f8").tobytes(),
            stdout=subprocess.PIPE,
            timeout=15,
            check=True,
        )
        estimate = np.frombuffer(out.stdout, dtype="<f8").reshape(-1, 9)
    reference = infer(rows, points, h)
    error = float(np.abs(estimate - reference).max())
    require(
        error < 1e-12 and np.array_equal(estimate[0], estimate[len(x)]),
        "Native mismatch",
    )
    return dict(
        points=len(points),
        dimensions=9,
        peak_error=error,
        repeated=True,
        invalid_returns_zero=True,
    )


def assess(rows, absent, h, curve):
    x, y, _ = kernel(rows)
    final = infer(rows, x, h)
    oof, folds, summary = outside(rows)
    jackknife = np.stack(
        [
            infer([r for r in rows if r["course"] != c], x, h)[:, 0]
            for c in sorted(folds)
        ]
    )
    evidence = []
    for i, r in enumerate(rows):
        evidence.append(
            dict(
                **r,
                authority=float(final[i, 0]),
                prior_fraction=float(final[i, 1]),
                uncertainty=float(final[i, 2]),
                oof=oof[i].tolist(),
                range_without_one_course=[
                    float(jackknife[:, i].min()),
                    float(jackknife[:, i].max()),
                ],
            )
        )
    # Report true non-monotonic historical doses without using them as labels.
    dose = Path("review/g1-tempo/dose.json")
    doc = json.loads(dose.read_bytes())
    require(
        doc["repeated"]
        and doc["protocol"]["matrix_sha256"] == sha(ROOT / "matrix.json"),
        "Dose mismatch",
    )
    check(Path("tools/tempo_dose.py"), doc["protocol"]["source_sha256"])
    dose_records = {}
    for case in sorted({r["case"] for r in doc["calibration"]}):
        a = sorted(
            [r for r in doc["calibration"] if r["case"] == case], key=lambda r: r["arm"]
        )
        require(
            [r["arm"] for r in a] == ["mix" + str(i) for i in range(9)], "Dose coverage"
        )
        dose_records[case] = dict(
            passed=[bool(r["passed"]) for r in a], falls=[bool(r["fall"]) for r in a]
        )
    cpp = verify(rows, h)
    report = dict(
        summary_sha256=SUMMARY,
        source_sha256=sha(Path(__file__)),
        header_sha256=sha(RT),
        matrix_sha256=sha(ROOT / "matrix.json"),
        dose_sha256=sha(dose),
        arms=list(ARMS),
        features=KEYS,
        scales=SCALES.tolist(),
        bandwidth=h,
        grid=list(BAND),
        selection_brier=curve,
        prior_mass=PRIOR,
        episodes=len(rows) + len(absent),
        matched=len(rows),
        absent=absent,
        rows=evidence,
        courses=folds,
        cpp=cpp,
        outcomes=dict(
            falls=y[:, :3].sum(axis=0).astype(int).tolist(),
            nonpasses=y[:, 3:].sum(axis=0).astype(int).tolist(),
        ),
        oof=summary,
        uncertainty=uncertainty(oof, y),
        dose_outcomes=dose_records,
        design="Historical matched first-plan sender feature vectors from Smooth. Confirm identical physical and shared forecast prefixes across Balance, Landing and Smooth, with both seeds and every link kept together in nested route holdout. No new route, scene identifier, episode label or outcome is a runtime query feature.",
        schema="y: three fall labels then three nonpass labels in arm order. oof: authority, prior fraction, uncertainty, then six probabilities in y order. Fixed-scale Gaussian distances, equal course mass, shrinkage to 0.5. Shared bandwidth by mean course Brier. Global risk comparisons come from training courses only within the outer fold.",
        decision="Severity = 0.75 fall + 0.25 nonpass. Uncertainty combines missing local support and disagreement of three historical policies. Fixed policy logit = 4.5 - 5.5 Landing severity - 7 (Landing minus Balance severity) - 1.5 uncertainty. Authority must be latched only on first accepted plan.",
        limits="The outer validation scores endpoint policy risks, not the unknown outcome of the interpolated action. Policy-level observations include later actions. Smooth is a separate constrained solver and does not identify any scalar gain. Uncertainty is a diagnostic, not a confidence interval. Earlier 9-dose runs are descriptive only. Nonmonotone dose effects require closed-loop validation.",
    )
    write_json(REPORT, report)
    print("native", cpp)
    print(report["outcomes"], report["uncertainty"])
    print({k: (v["course_brier"], v["course_constant"]) for k, v in summary.items()})
    print(
        "range",
        np.quantile(final[:, 0], [0, 0.5, 1]),
        np.max(np.ptp(jackknife, axis=0)),
    )


if __name__ == "__main__":
    assess(*freeze())
