"""Forecast double support against archived Bridge and fresh matched holdout trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from tools import bridge_contact as bc, bridge_contact_data as old
from tools import bridge_contact_fresh as extract, bridge_replay as replay
from tools import confluence_contact_data as d, confluence_contact_model as cm
from tools import confluence_contact_replay as reserve, confluence_contact_score as cs
from tools import pulse_contact as pc, pulse_contact_data as raw
from tools.pulse_contact_data import check

OUT = cm.OUT.with_name("contact.json")
MASKS = cm.OUT.with_name("contact-windows.json")
FIRST = replay.OUT / "fresh.json"
SECOND = reserve.SOURCE
ARCHIVE = replay.FINAL
PUBLIC = [FIRST, SECOND, ARCHIVE, bc.OUT, cm.OUT, bc.fit.OUT]


def get(f):
    return json.loads(f.read_bytes())


def dump(doc):
    return json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()


def fingerprint():
    files = PUBLIC + [
        Path("tools") / Path(m.__file__).name
        for m in (cm, d, extract, replay, reserve, cs)
    ]
    return {f.as_posix(): raw.digest(f) for f in files} | {
        "tools/confluence_contact.py": raw.digest(Path(__file__))
    }


def from_cache(path, source, generator):
    payload = get(path)
    check(
        payload["source"] == raw.digest(source)
        and payload["extraction"] == raw.digest(Path(extract.__file__))
        and payload["runner"] == raw.digest(Path(generator.__file__)),
        "Unmatched replay",
    )
    if source == FIRST:
        check(
            raw.digest(path) == get(ARCHIVE)["cache_sha256"],
            "Original Bridge cache changed",
        )
    rows = payload["windows"]
    valid = [r for r in rows if r["valid"] == cm.N]
    x, z, f = [np.array([r[k] for r in valid], float) for k in ("x", "z", "f")]
    return valid, x, z, pc.labels(f), [meta(r) for r in rows if r["valid"] != cm.N]


def meta(r):
    return dict(
        case=r["case"],
        course=r["course"],
        group=r["group"],
        t=r["t"],
        side=r["side"],
        valid=r["valid"],
        actor=r["actor"] if "actor" in r else r["arm"] + "_" + r["seed"],
    )


def bits(x):
    return f"{int(''.join('1' if q else '0' for q in x), 2):025x}"


def pack(rows, truth, v, model, bridge):
    pred = {
        "truth": truth["mode"][..., 3].astype(bool),
        "pulse": v[:, :, 0, 3] >= 0.50,
        "bus_10": v[:, :, 3, 3] >= bridge["decisions"]["bus_10"]["strict"]["selected"],
        "bus_20": v[:, :, 2, 3] >= bridge["decisions"]["bus_20"]["strict"]["selected"],
    }
    for name, tag in (("blend", "blend"), ("stack", "primary")):
        simple = name == "blend"
        for i, stage in enumerate(cm.STAGES):
            p = cm.blend(v, stage) if simple else cm.probability(model, v, stage)
            pred[name + "_" + "abc"[i]] = p >= model[tag]["cut"][i]
            if name == model["choice"] and i != 1:
                band = "warning" if i == 0 else "near"
                pred[band] = p >= model[("blend_" if simple else "") + band]["selected"]
    return [
        dict(**meta(r), bits={k: bits(m[j]) for k, m in pred.items()})
        for j, r in enumerate(rows)
    ]


def inputs(cached):
    model = cm.load()
    bridge = bc.load()
    lib = pc.Library(*pc.take(old.read("pact", True)[:3], cm.N))
    check(lib.courses == bridge["training_routes"], "Training population")
    ledger = {}
    censored = {}
    accord = old.read("accord", cached)
    r, x, y = pc.take(accord[:3], cm.N)
    all_ = pack(
        r, y, d.base(lib, bridge["weights"]["bus"], x, accord[3]), model, bridge
    )
    for name, primary in (("accord", True), ("regression", False)):
        ledger[name] = [a for a in all_ if (a["group"] in raw.LINKS) == primary]
        censored[name] = [
            meta(dict(**accord[0]["rows"][p["i"]], **p))
            for p in accord[0]["plans"]
            if p["valid"] < cm.N
            and (accord[0]["rows"][p["i"]]["group"] in raw.LINKS) == primary
        ]
    for name, path, source, gen in (
        ("bridge", replay.TEMP, FIRST, replay),
        ("reserve", reserve.CACHE, SECOND, reserve),
    ):
        rows, x, z, y, censored[name] = from_cache(path, source, gen)
        ledger[name] = pack(
            rows, y, d.base(lib, bridge["weights"]["bus"], x, z), model, bridge
        )
    return dict(
        sources=fingerprint(),
        windows=ledger,
        censored=censored,
        replay_sha256={p.name: raw.digest(p) for p in (replay.TEMP, reserve.CACHE)},
    )


def verify_coverage(payload, model):
    check(payload["sources"] == fingerprint(), "Source drift")
    ledger = payload["windows"]
    censored = payload["censored"]
    check(
        ledger.keys()
        == censored.keys()
        == {"accord", "regression", "bridge", "reserve"},
        "Missing test",
    )
    used = set(model["calibration"])
    for key, n in zip(
        ("accord", "regression", "bridge", "reserve"), (517, 251, 218, 46), strict=True
    ):
        rows = ledger[key] + censored[key]
        check(
            len(rows) == n == len({(r["actor"], r["case"], r["t"]) for r in rows})
            and all(r["valid"] >= cm.N for r in ledger[key])
            and all(0 < r["valid"] < cm.N for r in censored[key]),
            "Incomplete or repeated window",
        )
        courses = {r["course"] for r in rows}
        check(not courses.intersection(used), "Overlapping routes")
        used.update(courses)
    for name, file, arms in (
        ("bridge", FIRST, ("pulse", "brtrim")),
        ("reserve", SECOND, ("pulse",)),
    ):
        cases = {
            (r["actor"], r["case"]): r["plans"]
            for r in get(file)["rows"]
            if r["actor"][:-3] in arms
        }
        check(
            Counter(cases)
            == Counter((r["actor"], r["case"]) for r in ledger[name] + censored[name]),
            "Plan mismatch",
        )
    check(
        payload["replay_sha256"][replay.TEMP.name] == get(ARCHIVE)["cache_sha256"],
        "Changed hash",
    )


def summary(payload):
    model = cm.load()
    verify_coverage(payload, model)
    reports = {
        k: cs.panel(rows, model["choice"]) for k, rows in payload["windows"].items()
    }
    historic = get(bc.OUT)
    for name, old_doc in (
        ("accord", historic["new"]),
        ("regression", historic["regression"]),
        ("bridge", get(ARCHIVE)["metrics"]["all"]),
    ):
        for arm in ("pulse", "bus_10", "bus_20"):
            prev = old_doc[arm + ("_fixed" if arm == "pulse" else "_strict")]
            cur = reports[name]["all"][arm]
            check(
                prev["ticks"] == cur["ticks"]
                and all(
                    cur["events"][k] == prev["events"][k]
                    for k in ("hits", "misses", "false_alerts")
                ),
                "Changed baseline",
            )
    return dict(
        schema=1,
        shadow_only=True,
        promote=False,
        model=raw.digest(cm.OUT),
        windows_sha256=raw.digest(MASKS),
        choice=model["choice"],
        panels=reports,
        passed=all(g["screen"] for g in reports.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cached", action="store_true")
    p.add_argument("--verify", action="store_true")
    flags = p.parse_args()
    if not flags.verify:
        MASKS.write_bytes(dump(inputs(flags.cached)))
    report = summary(get(MASKS))
    if flags.verify:
        check(get(OUT) == report, "Different reconstructed statistics")
    else:
        OUT.write_bytes(dump(report))
    print(OUT, raw.digest(OUT), report["choice"], report["passed"])
    for name, panel in report["panels"].items():
        print(name, panel["n"])
        for arm, result in panel["all"].items():
            e, t = result["events"], result["ticks"]
            print(
                arm,
                t["misses"],
                t["false_alerts"],
                e["hits"],
                e["false_alerts"],
                e["median_notice_ms"],
                list(e["timely"].values()),
            )


if __name__ == "__main__":
    main()
