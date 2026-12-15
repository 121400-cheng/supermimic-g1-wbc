"""Score the frozen contact observer at packet time and through adoption in the Rebound closed loops."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools import eval_rebound as ev
from tools import fit_rebound as fit
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

GROUPS = ("primary", "noise", "nongap", "regression", "holdout_gap", "all")
FEET = ("left", "right")
LOG = ["t", "applied_seq"] + [s+"_"+k for s in FEET for k in ("support", "wall", "pit")]
DIAG = ["tick", "now_us", "sensor_us", "posted", "slot", "source_us", "fallback", "deferred",
        "adopted", "stop", "seq", "using_fallback", "peak"]
SCORES = [k+"_"+side for k in ("wall", "support", "release", "pit") for side in ("l", "r")]
TIMES = ("decision", "posted", "adopted", "applied")


def read_columns(path, checksum, names):
    check(path, checksum)
    with path.open(encoding="ascii") as f:
        header = next(f).strip().split(",")
        a = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in names], ndmin=2)
    require(np.isfinite(a).all(), "Non-finite contact log")
    return dict(zip(names, a.T, strict=True))


def dense_labels(bits):
    """Return a 500 Hz lookup table with tick 0 explicitly unscored. Preserve the 40 ms release history."""
    result = np.full((len(bits), 2), -1, np.int8)
    padded = np.pad(bits, ((9, 0), (0, 0), (0, 0)))
    for offset in range(10):
        result[1+offset::10] = fit.labels(padded[offset:])
    return result


def clusters(wall, clock, trigger):
    """Join same-foot contacts up to 40 ms apart, but score hits only on actual contact samples."""
    ticks = len(wall)
    marks = np.zeros((ticks+1, 2), dtype=bool)
    marks[clock["decision"]] = True
    alarms = {k: np.zeros_like(marks) for k in TIMES}
    for k, times in clock.items():
        if k in alarms:
            eligible = times >= 0
            alarms[k][times[eligible]] = trigger[eligible]
    events = []
    for j, side in enumerate(FEET):
        contacts = np.flatnonzero(wall[:, j])+1
        if not len(contacts):
            continue
        for group in np.split(contacts, np.flatnonzero(np.diff(contacts) > 20)+1):
            starts = int(group[0])
            event = dict(foot=side, onset_ms=2*starts,
                         with_decision=bool(((group % 10 == 0) & (group < ticks)).any()),
                         with_primary=bool(marks[group, j].any()))
            for k, alarm in alarms.items():
                hits = group[alarm[group, j]]
                event[k] = int(2*(hits[0]-starts)) if len(hits) else None
            events.append(event)
    return events


def episode(log, diag, ticks):
    """Score by submitted token, never by whichever command happened to be held on the posting tick."""
    t = np.arange(ticks)
    require(np.array_equal(t, diag["tick"]) and np.array_equal(t*2000, diag["now_us"])
            and len(log["t"]) == ticks and np.allclose(log["t"], (t+1)/500., rtol=0., atol=1.e-8),
            "Mismatched physics clock")
    for k in ("posted", "fallback", "deferred", "adopted", "stop", "using_fallback"):
        require(np.isin(diag[k], (0, 1)).all(), "Non-boolean diagnostic")
    for key, values in [(k, diag[k]) for k in ("slot", "seq", "source_us", "sensor_us")] + [
            ("applied_seq", log["applied_seq"])]:
        require(np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all(),
                "Invalid "+key)
    posts = diag["posted"].astype(bool)
    fallback = diag["fallback"].astype(bool)
    valid = posts & ~fallback & ~diag["stop"].astype(bool)
    require((~fallback | posts).all() and ((diag["slot"] > 0) == posts).all(), "Unposted observation")
    slots = diag["slot"][posts].astype(int)
    dispatch = t[posts]
    packet = (slots-1)*10
    require((np.diff(slots) > 0).all() and (packet <= dispatch).all() and (dispatch-packet < 10).all()
            and np.array_equal(diag["deferred"][posts], packet != dispatch)
            and np.array_equal(diag["sensor_us"][packet], diag["source_us"][posts])
            and (diag["source_us"][posts] <= 2000*packet).all()
            and (diag["source_us"][posts] % 2000 == 0).all(), "Bad source clock or duplicate slot")
    outputs = np.column_stack([diag[k] for k in SCORES]).astype(np.float32).reshape(ticks, 4, 2)
    require(np.isfinite(outputs).all() and (outputs >= 0).all() and (outputs.sum(axis=1) <= 1.00001).all()
            and not outputs[~posts | fallback].any() and not outputs[:, 3].any()
            and not diag["peak"][~posts | fallback].any() and (diag["peak"] >= 0).all(), "Bad observer output")
    scored = valid & (diag["slot"] > 1)
    ids = diag["slot"][scored].astype(int)
    active = diag["peak"][scored] > 0
    posted = t[scored]
    capacity = (ticks+9)//10 + 1
    adopted = np.full(capacity, -1, dtype=int)
    applied = np.full_like(adopted, -1)
    take = diag["adopted"].astype(bool)
    seq = diag["seq"][take].astype(int)
    require((np.diff(seq) > 0).all() and np.isin(seq, slots).all(), "Unknown adoption")
    adopted[seq] = t[take]
    selected = adopted[ids]
    require((selected[selected >= 0] >= posted[selected >= 0]).all()
            and not diag["using_fallback"][selected[selected >= 0]].any(), "Misattributed primary call")
    applied_ids, first = np.unique(log["applied_seq"].astype(int), return_index=True)
    require(np.isin(applied_ids[applied_ids > 0], seq).all(), "Unadopted action was applied")
    applied[applied_ids] = first
    require((applied[seq][applied[seq] >= 0] >= adopted[seq][applied[seq] >= 0]).all(), "Transport clock reversal")
    clock = dict(decision=(ids-1)*10, posted=posted, adopted=selected, applied=applied[ids],
                 sensor=(diag["source_us"][scored]//2000).astype(int))
    bits = np.column_stack([log[k] for k in LOG[2:]]).reshape(-1, 2, 3)
    truth = dense_labels(bits)
    labels = {k: truth[idx.clip(min=0)] for k, idx in clock.items()}
    trigger = outputs[scored, 0] >= np.float32(fit.TRIGGER)
    # Every initial packet lacks a preceding CSV state. Non-adopted actions carry a -1 index.
    require((labels["decision"] >= 0).all(), "Unlabeled decision")
    return dict(posted=int(posts.sum()), fallback=int(fallback.sum()), scored=len(ids), active=int(active.sum()),
                deferred=int(diag["deferred"][scored].sum()), trigger=trigger, labels=labels,
                support=outputs[scored, 1] >= .5, release=outputs[scored, 2] >= .5,
                active_mask=active, events=clusters(bits[:, :, 1], clock, trigger))


def binary(y, calls, label=2):
    present = y == label
    valid = y >= 0
    tp = int((calls & present).sum())
    fp = int((calls & valid & ~present).sum())
    fn = int((~calls & present).sum())
    tn = int((~calls & valid & ~present).sum())
    return dict(foot_slots=int(valid.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=fit.fraction(tp, tp+fp), recall=fit.fraction(tp, tp+fn),
                fpr=fit.fraction(fp, fp+tn), triggers_on_release=int((calls & (y == 4)).sum()))


def delays(events, k):
    values = [e[k] for e in events if e[k] is not None]
    return dict(hit=len(values), median_delay_ms=float(np.median(values)) if values else None,
                p95_delay_ms=int(np.quantile(values, .95, method="higher")) if values else None)


def summarize(blocks):
    counts = {k: sum(b[k] for b in blocks) for k in ("posted", "fallback", "scored", "active", "deferred")}
    y = np.concatenate([b["labels"]["decision"] for b in blocks])
    alarm = np.concatenate([b["trigger"] for b in blocks])
    active = np.concatenate([b["active_mask"] for b in blocks])
    extra = {k: binary(np.concatenate([b["labels"][k] for b in blocks]), alarm)
             for k in ("sensor", "posted", "adopted", "applied")}
    events = [e for b in blocks for e in b["events"]]
    timing = dict(total=len(events), with_decision=sum(e["with_decision"] for e in events),
                  with_primary=sum(e["with_primary"] for e in events), **delays(events, "decision"),
                  **{k: delays(events, k) for k in TIMES[1:]})
    return dict(episodes=len(blocks), **counts, **binary(y, alarm), events=timing, at=extra,
                active_window=binary(y[active], alarm[active]), pit_labels=int((y == 3).sum()),
                release=binary(y, np.concatenate([b["release"] for b in blocks]), 4),
                support=binary(y, np.concatenate([b["support"] for b in blocks]), 1))


def stratum(row):
    if row["split"] == "regression":
        return "regression"
    if row["scene"] != "gap":
        return "nongap"
    return "noise" if row.get("stress") else "primary"


def run(root, review):
    checksum = sha(root/"summary.json")
    doc = ev.relay.read(root/"summary.json")
    check(root/"matrix.json", doc["matrix_sha256"])
    protocol = ev.relay.read(root/"matrix.json")["protocol"]
    fit_doc = ev.relay.read(review/"contact.json")
    require(doc["complete"] and set(doc["actors"]) == set(ev.NAMES) and protocol["cases"] == ev.matrix()
            and protocol["screen"] == ev.SCREEN and fit_doc["source"] == ev.OLD_SHA
            and fit_doc["wall_threshold"] == fit.TRIGGER, "Different observer or trial matrix")
    for key, filename in (("observer_sha256", "contact.hpp"), ("weights_sha256", "contact_weights.hpp")):
        path = fit.RT/filename
        check(path, fit_doc[key])
        require(protocol["sources"][path.as_posix()] == fit_doc[key], "Unexpected contact model")
    check(Path(fit.__file__), fit_doc["code_sha256"])
    cases = {c["case"]: c for c in ev.matrix()}
    expected = {(name, c) for name in ev.NAMES for c in cases}
    require(len(doc["episodes"]) == len(expected) == 384 and
            {(r["actor"], r["case"]) for r in doc["episodes"]} == expected, "Incomplete test panel")
    grouped = {name: [] for name in ev.ARMS}
    for row in doc["episodes"]:
        spec = cases[row["case"]]
        require(row["course"] == spec["course"] and stratum(row) == stratum(spec), "Different course")
        a = episode(read_columns(root/row["csv"], row["csv_sha256"], LOG),
                    read_columns(root/row["diag"], row["diag_sha256"], DIAG+SCORES), row["ticks"])
        grouped[row["actor"].rsplit("_", 1)[0]].append(dict(a, stratum=stratum(spec)))
    arms = {}
    for name, records in grouped.items():
        arms[name] = {}
        for group in GROUPS:
            match = ("primary", "noise") if group == "holdout_gap" else (group,)
            arms[name][group] = summarize([b for b in records if group == "all" or b["stratum"] in match])
        print(name, arms[name]["primary"]["precision"], arms[name]["primary"]["recall"])
    report = dict(summary_sha256=checksum, matrix_sha256=doc["matrix_sha256"],
                  contact_sha256=sha(review/"contact.json"), source_sha256=sha(Path(__file__)),
                  wall_threshold=fit.TRIGGER, arms=arms,
                  scope="Frozen observer. No Rebound refit. Primary and noise are new gap trials. Nongap combines "
                        "stairs and flat. Regression can overlap observer training and is separate. Repeated arms "
                        "have different trajectories and must not be pooled as independent data.",
                  scoring="Posted counts include startup and fallback. Scored counts successful primary posts from "
                          "slot 2, including completed inference later discarded by the scheduler. Align the packet "
                          "decision to tick (slot-1)*10 and use the preceding post-step CSV record. Exclude fallback "
                          "posts, not a current primary post while a fallback is still held. Each packet scores two "
                          "feet. Wall threshold is inclusive. Release and support use 0.5 scores. Pit output disabled. "
                          "Active means posted peak correction >0, both feet scored, before adoption or transport. "
                          "at.* rescored the same alarms at sensor, dispatch, adoption and first application, excluding "
                          "unavailable or initial states at each clock. Undefined rates use null.",
                  events="Same-foot wall contacts separated by at most 40 ms form one event. The denominator includes "
                         "all impacts, even between decisions or during fallback. A hit needs a threshold alarm on the "
                         "contacting foot while an actual wall sample is present. with_decision counts contacts with "
                         "at least one 50 Hz boundary, with_primary requires a scored post. Delay from first actual "
                         "contact, conditional on hit. Additional clocks score alarms at dispatch, controller admission "
                         "and first physical application. These are not proofs of corrective action or recovery.")
    check(root/"summary.json", checksum)
    write_json(review/"detection.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--review", type=Path, default=ev.REVIEW)
    opts = p.parse_args()
    run(opts.root, opts.review)
