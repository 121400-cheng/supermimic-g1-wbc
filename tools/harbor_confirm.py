"""Follow-up on four failure boundaries. Freeze a recency veto before new seeds."""

from tools import bridge_review as br, harbor_risk as hr, harbor_review as review

ROUTES = (
    "gap246_offset99_v82_jitter",
    "gap250_offset99_v82_jitter",
    "gap248_offset100_v82_stress",
    "gap242_offset91_v82_jitter",
)
SEEDS = tuple(range(982111, 982117))
RULE = "Use the frozen risk decision only if recent holds > 0 and not (holds > 8 and recent >= 3). First post only."
NAME = "confirmation"


def confirm_design():
    source = hr.read("paired")["protocol"]["cases"]
    seen = {c["seed"] for c in source.values()}
    for tag in hr.PANELS:
        seen.update(c["seed"] for c in hr.cr.read(tag)["protocol"]["cases"].values())
    br.require(not seen.intersection(SEEDS), "Repeated disturbance")
    cases = {}
    for route in ROUTES:
        (src,) = [v for k, v in source.items() if k.split("_r")[0] == route]
        for seed in SEEDS:
            name = route + "_r" + str(seed)
            flags = list(src["flags"])
            flags[flags.index("--seed") + 1] = str(seed)
            cases[name] = dict(src, case=name, seed=seed, flags=flags)
    return cases


def prefer(r):
    if not r["requests"]:
        return False
    _, _, holds, recent, _ = r["requests"][0]["ack"]
    return recent > 0 and not (holds > 8 and recent >= 3)


def run(jobs):
    from tools import harbor_eval as he

    cases = confirm_design()
    targets = [(v, s) for v in cases.values() for s in ("s1", "s2")]
    files = [
        "tools/harbor_confirm.py",
        "review/g1-harbor/paired.json",
        "review/g1-harbor/model.json",
        "tools/harbor_eval.py",
        "tools/harbor_forced.py",
        "tools/harbor_risk.py",
    ]
    arm = ["cfbase", "cfzero", "hbrisk"]
    spec = dict(
        cases=cases,
        rule=RULE,
        seeds=list(SEEDS),
        arms=arm,
        native=he.sha(he.BIN),
        sources={p: br.digest(br.ROOT / p) for p in files},
    )
    receipt = he.ROOT / "confirm-lock.json"
    if receipt.exists():
        br.require(he.ev.read(receipt) == spec, "Changed follow-up")
    else:
        he.write_json(receipt, spec)
    print("Frozen", he.sha(receipt), flush=True)
    rows, scenes = he.collect(he.BIN, targets, arm, jobs)
    br.verify_sources(spec["sources"])
    he.check(he.BIN, spec["native"])
    he.write_json(
        hr.OUT / "confirmation.json", dict(protocol=spec, scenes=scenes, rows=rows)
    )


def analyze():
    doc = hr.read(NAME)
    spec = doc["protocol"]
    br.verify_sources(spec["sources"])
    br.require(
        spec["cases"] == confirm_design()
        and spec["seeds"] == list(SEEDS)
        and spec["rule"] == RULE
        and spec["native"] == hr.read("risk")["protocol"]["native"],
        "Follow-up protocol",
    )
    scenes = hr.read("paired")["scenes"]
    br.require(
        set(doc["scenes"]) == {c["course"] for c in spec["cases"].values()}
        and all(scenes[k] == s for k, s in doc["scenes"].items()),
        "Different scene",
    )
    arms = br.group(doc["rows"])
    base, zero, trial = [arms[k] for k in ("cfbase", "cfzero", "hbrisk")]
    br.require(
        len(doc["rows"]) == 144
        and set(base) == {k + "/" + s for k in spec["cases"] for s in ("s1", "s2")},
        "Lost case",
    )
    model = hr.read("model")
    for r in base.values():
        review.verify_trace(r, "cfbase")
    report, _ = review.panel({k: (base[k], zero[k], trial[k]) for k in base}, model)
    gated = {k: trial[k] if prefer(base[k]) else base[k] for k in base}
    report["recency_offline"] = review.describe({"base": base, "gated": gated})["gated"]
    report["per_seed"] = {
        s: review.describe(
            {
                name: {k: v for k, v in records.items() if "_r" + str(s) + "/" in k}
                for name, records in (("base", base), ("risk", trial), ("gated", gated))
            }
        )
        for s in map(str, SEEDS)
    }
    report["record_sha256"] = br.digest(hr.OUT / "confirmation.json")
    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if args.simulate:
        run(args.jobs)
    (hr.OUT / "confirmation-summary.json").write_bytes(
        (json.dumps(analyze(), indent=2, allow_nan=False) + "\n").encode()
    )
