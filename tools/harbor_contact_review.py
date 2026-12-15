"""Portable replay of Harbor contact metrics."""

import json
import hashlib
from statistics import mean

from tools import confluence_review as cr
from tools.bridge_review import require, group, key, verify_sources

FILE = cr.OUT.parent / "g1-harbor/contact.json"
MODES = ("hwatch", "hblend", "hshort", "hlong")
PANELS = {"regression": 8, "novel": 48, "repeat": 20}

HASHES = ("csv_sha256", "servo_sha256", "pose_sha256", "drive_sha256")


def cohort(row):
    name = row["case"]
    if "_r98204" in name:
        return "repeat"
    if any(
        name.startswith(f"gap{width}_offset{offset}_")
        for width, offset in (
            (220, 104),
            (229, -108),
            (241, 98),
            (248, 100),
            (256, -109),
            (266, 112),
        )
    ):
        return "novel"
    return "regression"


def available(r):
    return bool(r["plans"]) and not r["plans"][0].get("censored")


def panel(rows):
    tasks = group(rows)
    base = tasks["hwatch"]
    total, vs = {}, {}
    for mode, table in tasks.items():
        plans = [p for r in table.values() for p in r["plans"]]
        valid = [p for p in plans if not p.get("censored")]
        target = [r["plans"][0] for r in table.values() if available(r)]
        tp, fp, fn = [sum(p[k] for p in valid) for k in ("tp", "fp", "fn")]
        latch = [p for p in valid if p["latch"] is not None]
        hit = sum(p["observed"] for p in latch)
        total[mode] = dict(
            n=len(table),
            **{
                k: sum(r[k] for r in table.values())
                for k in (
                    "fall",
                    "stop",
                    "passed",
                    "clean_pass",
                    "above950",
                    "unresolved",
                )
            },
            plans=len(plans),
            complete=len(valid),
            latched=len(latch),
            confirmed=hit,
            acted=sum(p["acted"] > 0 for p in plans),
            active_ticks=sum(p["acted"] for p in plans),
            active_runs=sum(
                any(p["acted"] for p in r["plans"]) for r in table.values()
            ),
            tp=tp,
            fp=fp,
            fn=fn,
            recall=tp / (tp + fn) if tp + fn else None,
            precision=tp / (tp + fp) if tp + fp else None,
            first_eval=len(target),
            mean_first_ds_ms=mean(p["ds_ms"] for p in target) if target else None,
            mean_first_peak_n=mean(p["peak_n"] for p in target) if target else None,
        )
        if mode == "hwatch":
            continue

        def expanded(t):
            return {
                k: r | dict(zip(HASHES, r["physical"], strict=True))
                for k, r in t.items()
            }

        metrics = cr.compare(expanded(base), expanded(table))
        paired = [k for k in base if available(base[k]) and available(table[k])]

        def shift(field):
            return (
                mean(
                    table[k]["plans"][0][field] - base[k]["plans"][0][field]
                    for k in paired
                )
                if paired
                else None
            )

        peak = shift("peak_n")
        metrics.update(
            contact_pairs=len(paired),
            peak_delta_n=peak,
            ds_delta_ms=shift("ds_ms"),
            tilt_delta_deg=shift("tilt_deg"),
            contact_gate=bool(
                metrics["screen"]
                and metrics["changed"]
                and total[mode]["acted"]
                and peak is not None
                and peak <= 0
            ),
        )
        vs[mode] = metrics
    return dict(total=total, vs=vs)


def guard(prior):
    # Exploratory, proposed after the regression screen. The twelve forecast
    # slots are all computed at admission. No future controller inputs.
    return len(prior) == 12 and all(0.5 <= p <= 1.0 for p in prior)


def select(rows, proof):
    tasks = group(rows)
    require(set(proof) == tasks["hwatch"].keys(), "Missing branch proof")
    result = []
    for name, r in tasks["hwatch"].items():
        evidence = proof[name]
        ready = next((p for p in r["plans"] if p["latch"] is not None), None)
        require(
            evidence["clock"]
            == (None if ready is None else ready["t"] + ready["latch"])
            and evidence["watch"] == evidence["blend"]
            and len(evidence["watch"]) == 64,
            "Decision prefix",
        )
        prior = evidence["prior"]
        require(
            len(prior) == (0 if ready is None else min(12, 96 - ready["latch"]))
            and all(0 <= x <= 1 for x in prior),
            "Admission horizon",
        )
        source = tasks["hblend"][name] if guard(prior) else r
        result.extend([r, dict(source, actor="veto_" + r["actor"].rsplit("_", 1)[1])])
    return summarize(result)


def summarize(rows):
    result = {tag: panel([r for r in rows if cohort(r) == tag]) for tag in PANELS}
    result["all"] = panel(rows)
    return result


def shadow_events(rows):
    """Compare predictions on identical states, independent of treatment."""
    import numpy as np
    from tools import confluence_contact_score as cs

    watch = group(rows)["hwatch"]
    result = {}
    for tag in (*PANELS, "all"):
        valid = [
            p
            for r in watch.values()
            if tag == "all" or cohort(r) == tag
            for p in r["plans"]
            if not p.get("censored")
        ]

        def unpack(i):
            return np.stack(
                [
                    np.unpackbits(
                        np.frombuffer(bytes.fromhex(p["bits"][i]), np.uint8)
                    ).astype(bool)
                    for p in valid
                ]
            )

        truth = unpack(0)[:, :100]
        result[tag] = {}
        for i, branch in enumerate(("long", "short", "blend"), 1):
            mask = unpack(i)
            require(mask.shape == (len(valid), 96), "Contact mask")
            if branch == "blend":
                for plan, y, v in zip(valid, truth, mask, strict=True):
                    latch = next(
                        (j for j in range(2, 96) if v[j - 2 : j + 1].all()), None
                    )
                    require(
                        plan["latch"] == latch
                        and plan["ds_ms"] == int(2 * y.sum())
                        and plan["tp"] == int((y[4:] & v).sum())
                        and plan["fp"] == int((~y[4:] & v).sum())
                        and plan["fn"] == int((y[4:] & ~v).sum())
                        and plan["observed"]
                        == bool(latch is not None and y[latch + 4]),
                        "Contact labels",
                    )
            pred = np.pad(mask, ((0, 0), (4, 0)))
            issued = np.broadcast_to(cs.clock(10), truth.shape)
            result[tag][branch] = cs.events(truth, pred, issued)
    return result


def check_shadow(rows):
    prior = {}
    for name in ("counter", "routes"):
        prior.update(group(cr.read(name)["rows"])["cfbase"])
    paired = json.loads(FILE.with_name("paired.json").read_bytes())
    prior.update(group(paired["rows"])["cfbase"])
    for k, r in group(rows)["hwatch"].items():
        require(
            k in prior and r["physical"] == [prior[k][h] for h in HASHES],
            "Pulse physical mismatch " + k,
        )


def verify(doc=None):
    if doc is None:
        doc = json.loads(FILE.read_bytes())
    p = doc["protocol"]
    raw = (json.dumps(p, indent=2, allow_nan=False) + "\n").encode()
    require(hashlib.sha256(raw).hexdigest() == doc["protocol_sha256"], "Protocol")
    verify_sources(p["sources"])
    verify_sources(doc["analysis_sources"])
    rows = doc["rows"]
    tasks = group(rows)
    expected = {c + "/" + s for c, s in p["pairs"]}
    require(
        len(expected) == sum(PANELS.values()) == len(p["pairs"])
        and tuple(p["arms"]) == MODES
        and set(tasks) == set(MODES)
        and all(t.keys() == expected for t in tasks.values()),
        "Coverage",
    )
    for tag, n in PANELS.items():
        require(sum(cohort(r) == tag for r in rows) == n * len(MODES), "Panel " + tag)
    check_shadow(rows)
    require(doc["common_forecasts"] == shadow_events(rows), "Event matching")
    plans = []
    for r in rows:
        mode = r["actor"].split("_")[0]
        ref = tasks["hwatch"][key(r)]
        acts = any(plan["acted"] for plan in r["plans"])
        if mode == "hwatch":
            require(not acts, "Shadow acted")
        if not acts:
            require(r["physical"] == ref["physical"], "Unexplained action")
        for plan in r["plans"]:
            plans.append(plan)
            latched = plan["latch"]
            require(
                0 < plan["n"] <= 96 and (latched is None or 2 <= latched < plan["n"]),
                "Latch",
            )
            if plan["acted"]:
                require(
                    latched is not None and plan["first_act"] >= latched,
                    "Early intervention",
                )
            else:
                require(plan["first_act"] is None, "Action mismatch")
            if plan.get("censored"):
                require(r["ticks"] - plan["t"] < 100, "Spurious censoring")
                continue
            require(
                plan["n"] == 96
                and plan["tp"] + plan["fp"] + plan["fn"] <= 96
                and 0 <= plan["ds_ms"] <= 200
                and plan["peak_n"] >= 0
                and (not plan["observed"] or latched is not None),
                "Contact evidence",
            )
    parity = doc["parity"]
    n = sum(not pl.get("censored") for pl in plans)
    require(
        parity["complete"] == n
        and parity["targets"] == 96 * n
        and parity["changed"] == [0] * 3
        and len(parity["max_abs"]) == 3
        and max(parity["max_abs"]) < 1e-5,
        "Prediction mismatch",
    )
    for key_, count in (
        ("launch", len(plans)),
        ("rolling", sum(p["n"] - 1 for p in plans)),
    ):
        t = doc["timing"][key_]
        require(
            t["n"] == count
            and 0 < t["median_us"] <= t["p99_us"] <= t["max_us"]
            and 0 <= t["over_2ms"] <= count,
            "Timing evidence",
        )
    require(doc["summary"] == summarize(rows), "Scores changed")
    require(
        doc["exploratory"] == select(rows, doc["prefix"]), "Post hoc branch changed"
    )
    return doc


if __name__ == "__main__":
    data = verify()
    for name, part in data["summary"].items():
        print(name, part["total"]["hblend"], part["vs"]["hblend"])
    print(data["timing"], data["parity"])
