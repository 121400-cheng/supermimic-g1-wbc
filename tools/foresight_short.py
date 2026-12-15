"""Post hoc short-contact diagnostic on historical Cadence only.

Candidate weights stay offline. No changes to the frozen Foresight alarm or matrix.
"""

from __future__ import annotations
import argparse
import json
from hashlib import sha256
from pathlib import Path
import re
import numpy as np

from tools import foresight_fit as fit
from tools.cadence_fit import need, digest

REPORT = fit.REPORT.with_name("short.json")
# Label thresholds and selection rules are fixed before opening any candidate results.
VARIANTS = ("baseline", "equal_event", "short4", "multi", "short4_multi")
REASONS = (
    "no_history",
    "permission",
    "score",
    "margin",
    "confirmation",
    "cooldown",
    "detected",
)


def frozen():
    text = (fit.RT / "forecast_weights.hpp").read_text(encoding="ascii")

    def array(k):
        m = re.search(r"double " + k + r"\[\d+\] = \{([^}]+)\}", text)
        need(m is not None, "Missing weight")
        return np.fromstring(m[1].strip().rstrip(","), sep=",")

    params = []
    for k, shape in zip(
        ("w0", "b0", "w1", "b1", "w2", "b2"),
        ((48, 70), (48,), (24, 48), (24,), (1, 24), (1,)),
        strict=True,
    ):
        params.append(array(k).reshape(len(fit.SEEDS), *shape))
    return array("mean"), array("scale"), list(zip(*params, strict=True))


def future(s):
    """Additional onset heads for 2..14 and 42..64 ms, masked if censored."""
    n = len(s["y"])
    ids = s["y"]
    # Only eligible positive frames contribute to the event's total mass.
    count = np.bincount(ids[s["allow"]].ravel(), minlength=len(s["events"]) + 1)
    weight = 1.0 / np.maximum(count, 1)
    weight[0] = 1.0
    short = np.array([False] + [e[2] <= 10 for e in s["events"]])
    targets = np.zeros((n, 2, 2), bool)
    for j, side, _ in s["events"]:
        for head, (near, far) in enumerate(((1, 7), (21, 32))):
            if j >= near:
                targets[max(0, j - far) : j - near + 1, side, head] = True
    remain = (n - np.arange(n))[:, None]
    visible = (remain[:, :, None] >= np.array([7, 32])) | targets
    valid = s["allow"][:, None] & ((remain >= 20) | (ids > 0))
    return valid, weight[ids], short[ids], targets, visible


def training_arrays(samples, model):
    import torch

    cols = [[] for _ in range(6)]
    for s in samples:
        if s["part"] != "train":
            continue
        valid, event_weight, brief, aux, mask = future(s)
        for d, a in zip(
            cols,
            (fit.features(s["x"]), s["y"] > 0, event_weight, brief, aux, mask),
            strict=True,
        ):
            d.append(a[valid])
    x, y, w, b, z, obs = [np.concatenate(v) for v in cols]
    x = np.clip((x - model[0]) / model[1], -5, 5)
    # Compute event and duration weights on train only. Keep total positive mass fixed.
    weights = {"multi": np.ones(len(y))}
    for name, mul in [("equal_event", 1), ("short4", 4)]:
        c = w * np.where(b, mul, 1)
        weights[name] = np.where(y, c / c[y].mean(), 1.0)
    weights["short4_multi"] = weights["short4"]
    need(np.all(obs[z]), "Censored positive labels")

    # Auxiliary class weight under the same 96/416 stratified primary draw.
    def mixture(a):
        return (96 * a[y].mean(axis=0) + 416 * a[~y].mean(axis=0)) / 512

    ratio = mixture(obs & ~z) / np.maximum(mixture(z), 1.0e-6)
    pos_weight = np.minimum(ratio, 30.0)

    def tensor(v):
        return torch.tensor(v, dtype=torch.float32)

    pos = torch.tensor(np.flatnonzero(y))
    neg = torch.tensor(np.flatnonzero(~y))
    return dict(
        x=tensor(x),
        target=tensor(y),
        pos=pos,
        neg=neg,
        aux=tensor(z),
        mask=tensor(obs),
        pos_weight=tensor(pos_weight),
        weights={k: tensor(v) for k, v in weights.items()},
    )


def retrain(a, name, base):
    import torch
    from torch import nn
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    output = []
    multi = "multi" in name
    for seed in fit.SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(fit.WIDTH, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        params = list(net.parameters())
        if multi:
            with torch.random.fork_rng(devices=[]):
                extra = nn.Linear(24, 2)
            params += list(extra.parameters())
        opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.02)
        for step in range(fit.STEPS):
            index = torch.cat(
                [
                    a["pos"][torch.randint(len(a["pos"]), (96,))],
                    a["neg"][torch.randint(len(a["neg"]), (416,))],
                ]
            )
            if step == 900:
                opt.param_groups[0]["lr"] = 0.0006
            opt.zero_grad(set_to_none=True)
            z = a["x"][index]
            h = net[3](net[2](net[1](net[0](z))))
            loss = bce(
                net[4](h).flatten(),
                a["target"][index],
                weight=a["weights"][name][index],
            )
            if multi:
                aux = bce(
                    extra(h),
                    a["aux"][index],
                    weight=a["mask"][index],
                    pos_weight=a["pos_weight"],
                )
                loss = loss + 0.25 * aux
            loss.backward()
            opt.step()
        output.append([p.detach().double().numpy().round(7) for p in net.parameters()])
    return base[0], base[1], output


def attribute(s, t):
    """First failed stage, conditional on all prior stages having some eligible tick."""
    p = s["scores"]
    ok = s["allow"]
    pulse = fit.alarms(p, ok, t)
    cross = p >= np.float32(t)
    win = ok[:, None] & cross & ((p - p[:, ::-1]) > 0.08)
    confirmed = win & np.vstack([np.zeros((1, 2), bool), win[:-1]])
    out = []
    for j, foot, duration in s["events"]:
        if duration > 10:
            continue
        ticks = np.arange(max(0, j - 20), max(0, j - 7))
        permitted = ticks[ok[ticks]]
        if not ticks.size:
            reason = "no_history"
        elif not permitted.size:
            reason = "permission"
        elif not cross[permitted, foot].any():
            reason = "score"
        elif not win[permitted, foot].any():
            reason = "margin"
        elif not confirmed[permitted, foot].any():
            reason = "confirmation"
        elif not (pulse[permitted] == foot).any():
            reason = "cooldown"
        else:
            reason = "detected"
        near = np.flatnonzero(pulse == foot)
        lead = 2 * (j - near)
        in_range = lead[(lead >= 16) & (lead <= 40)]
        need((reason == "detected") == bool(len(in_range)), "Wrong attribution")
        out.append(
            dict(
                actor=s["meta"]["actor"],
                case=s["meta"]["case"],
                course=s["meta"]["course"],
                onset_ms=2 * j,
                foot=foot,
                duration_ms=duration,
                reason=reason,
                eligible_ticks=len(permitted),
                peak=float(p[permitted, foot].max()) if len(permitted) else None,
                adjacent_leads_ms=lead[(lead >= -20) & (lead <= 100)].tolist(),
            )
        )
    return out


def breakdown(samples, t):
    rows = [row for s in samples for row in attribute(s, t)]
    counts = {k: sum(r["reason"] == k for r in rows) for k in REASONS}
    summary = fit.score(samples, t)
    need(
        sum(counts.values()) == summary["short_events"]
        and counts["detected"] == summary["short_detected"],
        "Lost short event",
    )
    return summary, counts, rows


def evaluate(groups, model, baseline):
    for samples in groups.values():
        for s in samples:
            s["scores"] = fit.predict(s["x"], model)
            s["scores"][~s["allow"]] = 0.0
    t, curve = fit.select(groups["calibrate"])
    ref = baseline["totals"]["calibrate"]
    expanded = [r for r in curve if r["false"] <= 2 * ref["false"]]
    options = {"f1": t}
    if expanded:
        options["short_priority"] = max(
            expanded,
            key=lambda r: (r["short_detected"], r["f1"], -r["false"], r["threshold"]),
        )["threshold"]
    details = {}
    for key, cutoff in options.items():
        metrics = {}
        reasons = {}
        for split, rows in groups.items():
            metrics[split], reasons[split], events = breakdown(rows, cutoff)
            if split == "holdout":
                cases = events
        courses = {
            c: fit.score([r for r in groups[k] if r["meta"]["course"] == c], cutoff)
            for k, cs in fit.SPLITS.items()
            for c in cs
        }
        details[key] = dict(
            threshold=cutoff,
            totals=metrics,
            short_reasons=reasons,
            courses=courses,
            holdout_events=cases,
        )
    return dict(
        weights_sha256=sha256(fit.header(model, t)).hexdigest(),
        calibration=curve,
        policies=details,
    )


def passes(candidate, reference):
    return (
        candidate["short_detected"] > reference["short_detected"]
        and candidate["detected"] >= reference["detected"]
        and candidate["false"] <= reference["false"]
        and candidate["nongap_alarms"] == 0
    )


def main(out=REPORT):
    import torch

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    baseline = json.loads(fit.REPORT.read_bytes())
    need(
        baseline["source_sha256"] == digest(Path(fit.__file__))
        and baseline["capture_sha256"] == digest(fit.CAPTURE / "index.json")
        and baseline["weights_sha256"] == digest(fit.RT / "forecast_weights.hpp"),
        "Changed training source",
    )
    samples = fit.load()
    groups = {k: [s for s in samples if s["part"] == k] for k in fit.SPLITS}
    base = frozen()
    data = training_arrays(samples, base)
    results = {}
    for name in VARIANTS:
        model = base if name == "baseline" else retrain(data, name, base)
        info = evaluate(groups, model, baseline)
        if name == "baseline":
            need(
                info["policies"]["f1"]["totals"] == baseline["totals"]
                and info["weights_sha256"] == baseline["weights_sha256"],
                "Frozen baseline drift",
            )
        for label, policy in info["policies"].items():
            m = policy["totals"]
            policy["screen"] = {
                k: passes(m[k], baseline["totals"][k]) for k in ("calibrate", "holdout")
            }
            policy["eligible"] = all(policy["screen"].values())
            print(
                name,
                label,
                policy["threshold"],
                [
                    (m[k]["short_detected"], m[k]["detected"], m[k]["false"])
                    for k in ("calibrate", "holdout")
                ],
                policy["short_reasons"]["holdout"],
                flush=True,
            )
        results[name] = info
    report = dict(
        fit_sha256=digest(fit.REPORT),
        source_sha256=digest(Path(__file__)),
        torch=str(torch.__version__),
        splits=fit.SPLITS,
        aux_pos_weight=data["pos_weight"].tolist(),
        results=results,
        promote=False,
        scope="Post hoc fixed historical Cadence episodes only. 16..40 ms lead from send for every evaluation. "
        "Original calibration and holdout were already inspected. No new Foresight labels or hardware data. "
        "This study cannot validate motor response or closed-loop benefit. Repeated conditions share prefixes.",
        training="Use frozen training features, seeds and 96 positive / 416 negative draws. Equal-event weighting gives each "
        "represented event equal total positive weight. Short4 multiplies that weight by 4 for <=10 ms events. "
        "Multi adds two onset tasks at 2..14 and 42..64 ms with masked trailing negatives and loss multiplier 0.25. "
        "Auxiliary heads discarded. Combined variant uses both. Weights are hashed in the same header format as the baseline.",
        threshold="F1 threshold from 217 mm calibration or a short-priority alternative maximizing short detections under "
        "twice the frozen calibration false-alert count, ties by F1, fewer false alerts, higher threshold. "
        "Alternative omitted if no operating point meets that budget. All variants are reported.",
        screen="Exploratory only. More short hits, no loss of total hits, no increase in false alerts and no non-gap alarm "
        "on both calibration and historical holdout. No promotion or runtime edits.",
        attribution="Short events only. First failure across valid sender ticks for the correct foot. Reasons are missing history, "
        "no eligible frame (terrain or authorization), score below threshold, failed dominance margin, "
        "lack of two contiguous dominant frames, 100 ms lockout, or detected. Lead times in ms, negative after onset.",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORT)
    main(p.parse_args().out)
