"""Train Reach to predict a new same-foot wall onset 100 to 160 ms ahead."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import arc_fit as arc
from tools import foresight_fit as prev
from tools.cadence_fit import digest, need
from tools.train_step import write_json

RT = Path("tools/reach_rt")
WEIGHTS = RT / "early_weights.hpp"
REPORT = Path("review/g1-reach/early.json")
CENTERS = np.array([107.0, 123.0, 139.0, 154.0])
RANGES = ((100, 114), (116, 130), (132, 146), (148, 160))
MIN_MATCHES = 15


def onset(n, events):
    """Label only the nearest future same-foot event, preserving right censoring."""
    t = np.arange(n)
    ids = np.zeros((n, 2), np.int32)
    y = np.zeros((n, 2), np.int64)
    visible = np.repeat((t[:, None] + 80 <= n), 2, axis=1)
    for foot in range(2):
        last = 0
        for idx, (start, side, _) in enumerate(events, 1):
            if side != foot:
                continue
            need(last < start <= n, "Bad onset sequence")
            # Include a prior onset as an observed negative, never leap over it.
            first = max(last + 1 if last else 0, start - 80)
            visible[first : min(start + 1, n), foot] = True
            k = np.arange(first, max(first, start - 49))
            ids[k, foot] = idx
            y[k, foot] = 1 + (start - k - 50) // 8
            last = start
    return ids, y, visible


def load():
    samples = arc.load()
    for s in samples:
        s["arc_ids"] = s["ids"]
        s["ids"], s["target"], s["visible"] = onset(len(s["x"]), s["events"])
    return samples


def prepare(samples, model):
    for s in samples:
        mass = arc.predict(s["x"], model)
        score = mass.sum(2)
        eta = (mass * CENTERS).sum(2) / np.maximum(score, 1.0e-30)
        score[~s["allow"]] = 0.0
        s["scores"] = score.astype(np.float32)
        s["eta"] = eta.astype(np.float32)


def signals(s, threshold):
    pulse = prev.alarms(s["scores"], s["allow"], threshold)
    t = np.flatnonzero(pulse >= 0)
    eta = np.zeros(len(pulse), np.float32)
    eta[t] = s["eta"][t, pulse[t]]
    return pulse, eta


def credit(s, hit, eta):
    """Match sender alarms to physical onsets. A single event can earn one hit."""
    t = np.flatnonzero(hit >= 0)
    matched = {}
    for k in t:
        side = int(hit[k])
        idx = int(s["ids"][k, side])
        if not idx:
            continue
        event, foot, duration = s["events"][idx - 1]
        lead = (event - int(k)) * 2
        need(
            idx not in matched and foot == side and 100 <= lead <= 160,
            "Invalid event credit",
        )
        matched[idx] = dict(
            tick=int(k), lead=lead, error=abs(float(eta[k]) - lead), duration=duration
        )
    return t, matched


def metrics(samples, threshold):
    alarms = detected = events = false_first = first_alarms = short = short_detected = (
        contact_episodes
    ) = 0
    first_detected = nongap = nongap_alarms = censored_alarms = 0
    lead = []
    absolute = []
    for s in samples:
        hit, eta = signals(s, threshold)
        t, matches = credit(s, hit, eta)
        alarms += len(t)
        events += len(s["events"])
        detected += len(matches)
        short += sum(e[2] <= 10 for e in s["events"])
        short_detected += sum(m["duration"] <= 10 for m in matches.values())
        if s["events"]:
            contact_episodes += 1
            first = min(e[0] for e in s["events"])
            first_detected += int(any(s["events"][k - 1][0] == first for k in matches))
        if len(t):
            first_alarms += 1
            false_first += int(s["ids"][t[0], hit[t[0]]] == 0)
            censored_alarms += int((~s["visible"][t, hit[t]]).sum())
        if not s["meta"]["course"].startswith("gap"):
            nongap += 1
            nongap_alarms += len(t)
        lead.extend(m["lead"] for m in matches.values())
        absolute.extend(m["error"] for m in matches.values())
    return dict(
        episodes=len(samples),
        events=events,
        alarms=alarms,
        detected=detected,
        false=alarms - detected,
        censored_alarms=censored_alarms,
        precision=detected / alarms if alarms else None,
        recall=detected / events if events else None,
        f05=5 * detected / (4 * alarms + events) if events + alarms else None,
        first_alarms=first_alarms,
        first_matched=first_alarms - false_first,
        first_precision=1 - false_first / first_alarms if first_alarms else None,
        contact_episodes=contact_episodes,
        first_event_detected=first_detected,
        short_events=short,
        short_detected=short_detected,
        nongap_episodes=nongap,
        nongap_alarms=nongap_alarms,
        lead_ms_median=float(np.median(lead)) if lead else None,
        lead_ms_quantiles=np.percentile(lead, [10, 50, 90]).tolist() if lead else None,
        by_lead_ms={
            str(lo) + "_" + str(hi): sum(lo <= t <= hi for t in lead)
            for lo, hi in RANGES
        },
        eta_mae_ms=float(np.mean(absolute)) if absolute else None,
    )


def select(samples):
    cal = [s for s in samples if s["part"] == "calibrate"]
    curve = [dict(threshold=h / 100, **metrics(cal, h / 100)) for h in range(10, 100)]
    usable = [r for r in curve if r["detected"] >= MIN_MATCHES]
    need(usable, "Too few calibration detections")
    best = max(usable, key=lambda r: (r["f05"], -r["false"], r["threshold"]))
    return best["threshold"], curve


def header(model, threshold):
    return (
        prev.header(model, threshold)
        .replace(b"foresight::forecast_weights", b"reach::early_weights")
        .replace(b"Frozen Cadence onset", b"Reach 100-160 ms onset")
    )


def fit():
    samples = load()
    print("Checked", len(samples), flush=True)
    model, training = arc.train(samples)
    print(training, flush=True)
    prepare([s for s in samples if s["part"] == "calibrate"], model)
    threshold, curve = select(samples)
    print(
        "Calibration", next(r for r in curve if r["threshold"] == threshold), flush=True
    )
    data = header(model, threshold)
    RT.mkdir(exist_ok=True, parents=True)
    if WEIGHTS.exists():
        need(WEIGHTS.read_bytes() == data, "Weights changed")
    else:
        WEIGHTS.write_bytes(data)
    return samples, model, training, threshold, curve


PROBE = r"""
#include "tools/reach_rt/early.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main(){
    arc::Horizon arc;
    reach::Early early,disabled;
    std::array<float,116> x{};
    x[111]=std::numeric_limits<float>::quiet_NaN();
    const auto bad=early.step(x,true);
    if(bad.hit!=-1 || bad.eta_ms || bad.scores[0] || bad.scores[1]) return 1;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1){
        float budget;
        if(std::fread(&budget,sizeof(budget),1,stdin)!=1)return 2;
        early.reset();
        arc.reset();
        disabled.reset();
        int close=0;
        for(std::uint32_t i=0;i<n;++i){
            if(std::fread(x.data(),sizeof(float),x.size(),stdin)!=x.size())return 3;
            if(close) --close;
            if(i%10==0 && x[109]<x[110] && x[109]<.40f && x[110]>-.34f) close=120;
            const bool permit=close && x[112]==1 && x[111]>=0 && x[111]<=20 &&
                              x[115]>=0 && x[115]+budget<60;
            const auto a=arc.step(x,budget,true), e=early.step(x,permit), off=disabled.step(x,false);
            if(off.hit!=-1 || off.eta_ms || off.scores[0] || off.scores[1])return 4;
            const float row[]={e.scores[0],e.scores[1],float(e.hit),e.eta_ms,e.window_ms,
                               float(permit),float(a.hit),a.eta_ms};
            if(std::fwrite(row,sizeof(float),8,stdout)!=8)return 5;
        }
    }
    return std::ferror(stdin) ? 6 : 0;
}
"""


def native(samples):
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as f:
        exe = Path(tmp) / "probe"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-I.",
                "-x",
                "c++",
                "-",
                "-o",
                str(exe),
            ],
            input=PROBE.encode(),
            check=True,
            timeout=90,
        )
        for s in samples:
            f.write(len(s["x"]).to_bytes(4, "little"))
            f.write(np.asarray(s["budget"], dtype="<f4").tobytes())
            f.write(s["x"].astype("<f4", copy=False).tobytes())
        f.seek(0)
        binary = subprocess.run(
            [str(exe)], stdin=f, stdout=subprocess.PIPE, check=True, timeout=240
        ).stdout
    sizes = [len(s["x"]) for s in samples]
    rows = np.frombuffer(binary, dtype="<f4").reshape(sum(sizes), 8)
    return np.split(rows, np.cumsum(sizes)[:-1])


def verify(samples, threshold, old):
    baseline = {(r["actor"], r["case"]): r["adaptive"] for r in old["episodes"]}
    actual = native([*samples, samples[0]])
    need(np.array_equal(actual[0], actual[-1]), "Across-episode leakage")
    peak = np.zeros(6)
    for s, data in zip(samples, actual[:-1], strict=True):
        hit, eta = signals(s, threshold)
        ref = np.column_stack(
            [s["scores"], hit, eta, np.full(len(hit), 130.0), s["allow"]]
        )
        peak = np.maximum(peak, np.abs(data[:, :6] - ref).max(0))
        arc_hit = data[:, 6].astype(int)
        t = np.flatnonzero(arc_hit >= 0)
        ids = s["arc_ids"][t, arc_hit[t]]
        m = s["meta"]
        row = baseline.pop((m["actor"], m["case"]))
        need(
            len(t) == row["alarms"] and int((ids > 0).sum()) == row["detected"],
            "Arc baseline changed",
        )
        s["arc_hit"] = arc_hit
    need(
        not baseline and np.all(peak <= [1.0e-6, 1.0e-6, 0.0, 1.0e-5, 0.0, 0.0]),
        "Native mismatch " + str(peak),
    )
    return dict(
        ticks=sum(len(s["x"]) for s in samples),
        episodes=len(samples),
        max_score_error=float(peak[:2].max()),
        max_eta_error_ms=float(peak[3]),
        reset_exact=True,
        alarm_exact=True,
        permission_exact=True,
        disabled_silent=True,
        arc_counts_exact=True,
    )


def matched_map(hit, ids):
    t = np.flatnonzero(hit >= 0)
    return {int(ids[j, hit[j]]): int(j) for j in t if ids[j, hit[j]]}


def quantiles(values):
    return np.percentile(values, [10, 50, 90]).tolist() if values else None


def comparison(samples, threshold):
    """Alarms on the same unmodified trajectory. No closed-loop benefit is assumed."""
    common = []
    first_gain = []
    early_only = arc_only = neither = prior_alarms = prior_hits = 0
    before = before_valid = before_same = coincident = after = arc_only_first = (
        neither_first
    ) = 0
    misses = {
        k: 0
        for k in (
            "onset_now",
            "lead_2_98",
            "lead_162_220",
            "lead_over_220",
            "none_seen",
            "censored",
        )
    }
    for s in samples:
        early, _ = signals(s, threshold)
        old = s["arc_hit"]
        e = matched_map(early, s["ids"])
        a = matched_map(old, s["arc_ids"])
        events = set(e) & set(a)
        common.extend((a[k] - e[k]) * 2 for k in events)
        early_only += len(set(e) - set(a))
        arc_only += len(set(a) - set(e))
        neither += len(s["events"]) - len(set(e) | set(a))
        t = np.flatnonzero(early >= 0)
        other = np.flatnonzero(old >= 0)
        prior_alarms += len(other)
        prior_hits += len(a)
        for i in t:
            foot = early[i]
            if s["ids"][i, foot]:
                continue
            onset = next((j for j, f, _ in s["events"] if f == foot and j >= i), None)
            if onset is None:
                key = "none_seen" if s["visible"][i, foot] else "censored"
            elif onset == i:
                key = "onset_now"
            else:
                delta = (onset - i) * 2
                key = (
                    "lead_2_98"
                    if delta < 100
                    else "lead_162_220"
                    if delta <= 220
                    else "lead_over_220"
                )
            misses[key] += 1
        if len(t) and (not len(other) or t[0] < other[0]):
            before += 1
            first = int(s["ids"][t[0], early[t[0]]])
            before_valid += int(first > 0)
            if len(other) and first and first == s["arc_ids"][other[0], old[other[0]]]:
                before_same += 1
                first_gain.append(int(2 * (other[0] - t[0])))
        elif len(t):
            coincident += int(t[0] == other[0])
            after += int(t[0] > other[0])
        elif len(other):
            arc_only_first += 1
        else:
            neither_first += 1
    need(
        before + coincident + after + arc_only_first + neither_first == len(samples),
        "First-alarm partition",
    )
    return dict(
        arc_alarms=prior_alarms,
        arc_detected=prior_hits,
        matched_by_both=len(common),
        early_only=early_only,
        arc_only=arc_only,
        neither=neither,
        earlier=sum(v > 0 for v in common),
        same_time=sum(v == 0 for v in common),
        later=sum(v < 0 for v in common),
        paired_lead_gain_ms=quantiles(common),
        early_false=misses,
        first=dict(
            early_preempts=before,
            valid_preemptions=before_valid,
            both_match_same_event=before_same,
            paired_lead_gain_ms=quantiles(first_gain),
            tie=coincident,
            arc_precedes=after,
            arc_only=arc_only_first,
            no_alarm=neither_first,
        ),
    )


def summarize(samples, threshold):
    result = metrics(samples, threshold)
    result["comparison"] = comparison(samples, threshold)
    c = result["comparison"]
    need(
        result["detected"] == c["early_only"] + c["matched_by_both"]
        and result["events"]
        == sum(c[k] for k in ("matched_by_both", "early_only", "arc_only", "neither"))
        and result["false"] == sum(c["early_false"].values()),
        "Broken event accounting",
    )
    return result


def run():
    old = json.loads(arc.REPORT.read_bytes())
    for name, key in (
        ("horizon.hpp", "header_sha256"),
        ("horizon_weights.hpp", "weights_sha256"),
    ):
        need(digest(arc.RT / name) == old[key], "Changed native baseline")
    samples, model, training, t, curve = fit()
    prepare([s for s in samples if s["part"] != "calibrate"], model)
    cpp = verify(samples, t, old)
    totals = {
        k: summarize([s for s in samples if s["part"] == k], t) for k in prev.SPLITS
    }
    courses = {
        c: summarize([s for s in samples if s["meta"]["course"] == c], t)
        for c in prev.SPLITS["holdout"]
    }
    report = dict(
        source_sha256=digest(Path(__file__)),
        capture_sha256=arc.INDEX,
        summary_sha256=prev.SOURCE,
        header_sha256=digest(RT / "early.hpp"),
        weights_sha256=digest(WEIGHTS),
        arc_fit_sha256=digest(arc.REPORT),
        feature_source_sha256=digest(Path(arc.__file__)),
        foresight_source_sha256=digest(Path(prev.__file__)),
        splits=prev.SPLITS,
        threshold=t,
        training=training,
        cpp=cpp,
        totals=totals,
        holdout_courses=courses,
        calibration_curve=curve,
        confirmation_ticks=2,
        cooldown_ms=100,
        margin=0.08,
        window_ms=130,
        scope="Frozen historical Cadence and Foresight observations only, split by whole route. The same "
        "holdout has been inspected in prior work. No new campaign samples. Alarm timing is not closed-loop benefit.",
        target="First upcoming physical same-foot wall onset in 100..160 ms. Gaps of 40 ms or less merge. "
        "Current onset is negative. Right-censored unknown negatives excluded from training and retained "
        "as misses for precision. Events are counted once; recall includes unreachable events and disabled periods.",
        selection="Maximize F0.5 on route 217 for thresholds 0.10..0.99 in steps of 0.01 with at least 15 matches. "
        "Break ties by fewer false alarms and then larger threshold.",
        comparison="Original Arc adaptive alarms use their own 40..120 ms criterion. Each pairing requires an "
        "identical episode, foot and physical event. Positive gain is extra lead in ms. Quantiles are p10, "
        "median and p90. First preemption includes early-only episodes, with Arc priority at ties.",
    )
    write_json(REPORT, report)
    print(cpp, flush=True)
    print(totals["holdout"], flush=True)


if __name__ == "__main__":
    run()
